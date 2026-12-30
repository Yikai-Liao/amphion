//! Shared multi-polarization string choir port operators (`DiracJunction` bridge coupling,
//! Kirchhoff-Carrier SAV, implicit-midpoint resistive cloth damper, and [`PluckedKeyVoice`]).
//!
//! Separated cleanly from `ConcertPiano`'s struck 2-DOF hammer [`super::KeyVoice`] so neither
//! voice type carries dead fields from the other while sharing all continuum string-bridge ports.

use super::super::piano_spec::MAX_PARTIALS;
use super::super::string_scale::{PluckedChoirScale, PluckedKeyScale};
use super::KeyboardMacroMods;
use crate::math::simd;
use crate::phs::{
    DiracJunction, ModalAccess, ModalBank, ModalBankSpec, ModalDiscretization, PassiveSubsystem,
    PluckExciter, PortExciter, PrimitiveUsageCounters,
};
use fearless_simd::{Level, dispatch, prelude::*};
use fearless_simd_macros::simd;
use std::f64::consts::PI;

/// Adaptive-width SIMD `y[i] += alpha * x[i]` for branchless bridge/harp modal scatter.
#[inline]
pub(crate) fn axpy_f64(level: Level, alpha: f64, x: &[f64], y: &mut [f64]) {
    dispatch!(level, simd => axpy_f64_impl(simd, alpha, x, y));
}

#[simd]
fn axpy_f64_impl<S: Simd>(simd: S, alpha: f64, x: &[f64], y: &mut [f64]) {
    let lanes = S::f64s::LEN;
    let n = x.len().min(y.len());
    let vec_end = (n / lanes) * lanes;
    let va = S::f64s::splat(simd, alpha);
    let mut i = 0;
    while i < vec_end {
        let vx = S::f64s::from_slice(simd, &x[i..i + lanes]);
        let vy = S::f64s::from_slice(simd, &y[i..i + lanes]);
        (vy + va * vx).store_slice(&mut y[i..i + lanes]);
        i += lanes;
    }
    while i < n {
        y[i] += alpha * x[i];
        i += 1;
    }
}

/// Adaptive-width SIMD `sum_i w[i] * (q[i]^2 + p[i]^2)` for exact precomputed Cayley dissipation.
#[inline]
pub(crate) fn weighted_energy_f64(level: Level, w: &[f64], q: &[f64], p: &[f64]) -> f64 {
    dispatch!(level, simd => weighted_energy_f64_impl(simd, w, q, p))
}

#[simd]
fn weighted_energy_f64_impl<S: Simd>(simd: S, w: &[f64], q: &[f64], p: &[f64]) -> f64 {
    let lanes = S::f64s::LEN;
    let n = w.len().min(q.len()).min(p.len());
    let vec_end = (n / lanes) * lanes;
    let mut acc = S::f64s::splat(simd, 0.0);
    let mut i = 0;
    while i < vec_end {
        let vw = S::f64s::from_slice(simd, &w[i..i + lanes]);
        let vq = S::f64s::from_slice(simd, &q[i..i + lanes]);
        let vp = S::f64s::from_slice(simd, &p[i..i + lanes]);
        acc += vw * (vq * vq + vp * vp);
        i += lanes;
    }
    let mut total: f64 = acc.as_slice().iter().copied().sum();
    while i < n {
        total += w[i] * (q[i] * q[i] + p[i] * p[i]);
        i += 1;
    }
    total
}

/// Per-frame physical result returned by [`PluckedKeyVoice::step`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PluckedStepResult {
    /// Net vertical bridge force (`N`).
    pub fv: f64,
    /// Net horizontal bridge rocking force (`N`).
    pub fh: f64,
    /// Genuine physical dissipation integrated over the step (`J >= 0`).
    pub dissipated_j: f64,
    /// Genuine mechanical pluck work injected by the quill over the step (`J`).
    pub external_work_j: f64,
    /// Optional subtle passive wooden jack-fall impulse (`N`, zero in lossless audit).
    pub jack_fall_impulse_n: f64,
}

/// Lossless 2-way [`DiracJunction`] bridge coupling between a slice of string slots and a
/// soundboard [`ModalBank`], using a branchless SIMD fast path when active modes are unculled
/// and falling back automatically to per-mode masking under Nyquist culling.
#[allow(clippy::too_many_arguments)]
pub(crate) fn couple_choir_bridge_axis(
    slots: &mut [ModalBank],
    pol: &[f64; 3],
    bridge_phi_norm: &[f64],
    sb_phi: &[f64],
    sb_inv_mass_precomp: f64,
    board_all_active: bool,
    board: &mut ModalBank,
    n_act: usize,
    dt: f64,
    counters: &mut PrimitiveUsageCounters,
) -> f64 {
    let n_sb = sb_phi.len().min(board.padded_len);
    if n_sb == 0 || n_act == 0 {
        return 0.0;
    }
    let (v_sb, b_inv) = if board_all_active {
        (
            simd::dot_f64(board.simd_level(), &sb_phi[..n_sb], &board.p[..n_sb]),
            sb_inv_mass_precomp,
        )
    } else {
        let mut vs = 0.0_f64;
        let mut bi = 0.0_f64;
        for i in 0..n_sb {
            if board.omega_prewarped[i] > 0.0 {
                let c = sb_phi[i];
                vs += c * board.p[i];
                bi += c * c;
            }
        }
        (vs, bi)
    };
    if b_inv <= 1.0e-18 {
        return 0.0;
    }

    let n_slots = slots.len().min(3);
    // String partials are strictly monotonic in frequency, so checking the highest partial suffices.
    let slots_all_active = slots[..n_slots]
        .iter()
        .all(|s| s.omega_prewarped[n_act - 1] > 0.0);
    let (mut f0, mut a_inv) = (0.0_f64, 0.0_f64);
    if slots_all_active {
        let pol2_tot: f64 = pol[..n_slots].iter().map(|&p| p * p).sum();
        if pol2_tot <= 0.0 {
            return 0.0;
        }
        match n_slots {
            2 => {
                let (p0, p1) = (pol[0], pol[1]);
                let (s0, s1) = (&slots[0].p[..n_act], &slots[1].p[..n_act]);
                for k in 0..n_act {
                    let phi_k = bridge_phi_norm[k];
                    f0 += phi_k * (p0 * s0[k] + p1 * s1[k]);
                    a_inv += phi_k * phi_k;
                }
            }
            3 => {
                let (p0, p1, p2) = (pol[0], pol[1], pol[2]);
                let (s0, s1, s2) = (
                    &slots[0].p[..n_act],
                    &slots[1].p[..n_act],
                    &slots[2].p[..n_act],
                );
                for k in 0..n_act {
                    let phi_k = bridge_phi_norm[k];
                    f0 += phi_k * (p0 * s0[k] + p1 * s1[k] + p2 * s2[k]);
                    a_inv += phi_k * phi_k;
                }
            }
            _ => {
                for k in 0..n_act {
                    let phi_k = bridge_phi_norm[k];
                    let mut vp = 0.0_f64;
                    for m in 0..n_slots {
                        vp += pol[m] * slots[m].p[k];
                    }
                    f0 += phi_k * vp;
                    a_inv += phi_k * phi_k;
                }
            }
        }
        a_inv *= pol2_tot;
    } else {
        for k in 0..n_act {
            let phi_k = bridge_phi_norm[k];
            let mut pol2_k = 0.0_f64;
            let mut vp = 0.0_f64;
            for m in 0..n_slots {
                if slots[m].omega_prewarped[k] > 0.0 {
                    let pm = pol[m];
                    pol2_k += pm * pm;
                    vp += pm * slots[m].p[k];
                }
            }
            if pol2_k > 0.0 {
                f0 += phi_k * vp;
                a_inv += pol2_k * phi_k * phi_k;
            }
        }
    }
    if a_inv <= 1.0e-18 {
        return 0.0;
    }

    let (f_mid, vsb_mid) =
        DiracJunction::cayley_2way_counted(counters, a_inv, b_inv, f0, v_sb, dt);

    let dt_v = dt * vsb_mid;
    let simd_level = board.simd_level();
    if slots_all_active {
        for m in 0..n_slots {
            let scale = -pol[m] * dt_v;
            if scale != 0.0 {
                axpy_f64(
                    simd_level,
                    scale,
                    &bridge_phi_norm[..n_act],
                    &mut slots[m].p[..n_act],
                );
            }
        }
    } else {
        for k in 0..n_act {
            let dp = dt_v * bridge_phi_norm[k];
            for m in 0..n_slots {
                if slots[m].omega_prewarped[k] > 0.0 {
                    slots[m].p[k] -= pol[m] * dp;
                }
            }
        }
    }

    let dt_f = dt * f_mid;
    if board_all_active {
        axpy_f64(simd_level, dt_f, &sb_phi[..n_sb], &mut board.p[..n_sb]);
    } else {
        for i in 0..n_sb {
            if board.omega_prewarped[i] > 0.0 {
                board.p[i] += dt_f * sb_phi[i];
            }
        }
    }
    f_mid
}

/// Lossless Kirchhoff-Carrier SAV tension-modulation step across `slots` returning
/// `(slope_1, highest_live_partial, max_amp, exact_sav_dissipated_j)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_kirchhoff_sav_cayley(
    slots: &mut [ModalBank],
    psi_sav: &mut f64,
    pol_gamma: &[f64; 3],
    sqrt_m_single: f64,
    sav_sqrt_eal: f64,
    sav_loss_decay: f64,
    part_inv_omega0: &[f64; MAX_PARTIALS],
    slope_k: &[f64; MAX_PARTIALS],
    n_act: usize,
    dt: f64,
    lossless: bool,
    sav_scale: f64,
    counters: &mut PrimitiveUsageCounters,
) -> (f64, usize, f64, f64) {
    let n_slots = slots.len().min(3);
    let inv_sqrt_m = 1.0 / sqrt_m_single;
    let pref = 0.5 * sav_sqrt_eal * sav_scale * inv_sqrt_m;
    let mut b_vec = [0.0_f64; MAX_PARTIALS];
    let (mut a_sav, mut f_sav0, mut sl1, mut highest_live, mut max_q) =
        (0.0, 0.0, 0.0, 0usize, 0.0_f64);
    for k in 0..n_act {
        let inv_w_sm = inv_sqrt_m * part_inv_omega0[k];
        let (mut q_proj, mut p_proj, mut amp, mut pol2_k) = (0.0, 0.0, 0.0_f64, 0.0_f64);
        for m in 0..n_slots {
            if slots[m].omega_prewarped[k] <= 0.0 {
                continue;
            }
            let (q, p) = (slots[m].q[k], slots[m].p[k]);
            let pg = pol_gamma[m];
            q_proj += pg * q;
            p_proj += pg * p;
            pol2_k += pg * pg;
            amp = amp.max((q.abs() + p.abs()) * inv_w_sm);
        }
        if lossless || amp > 1.0e-7 {
            highest_live = k + 1;
        }
        max_q = max_q.max(amp);
        let q_disp = q_proj * inv_w_sm;
        let sk = slope_k[k];
        if k == 0 {
            sl1 = sk * q_disp;
        }
        let bk = pref * (sk * sk) * q_disp;
        b_vec[k] = bk;
        a_sav += pol2_k * bk * bk;
        f_sav0 += bk * p_proj;
    }
    let mut diss_sav = 0.0_f64;
    if n_act > 0 && a_sav > 0.0 {
        let (_, psi_bar) =
            DiracJunction::cayley_2way_counted(counters, a_sav, 1.0, f_sav0, *psi_sav, dt);
        let psi_plus = 2.0 * psi_bar - *psi_sav;
        if lossless {
            *psi_sav = psi_plus;
        } else {
            *psi_sav = psi_plus * sav_loss_decay;
            diss_sav = 0.5 * (1.0 - sav_loss_decay * sav_loss_decay).max(0.0) * psi_plus * psi_plus;
        }
        for k in 0..n_act {
            let dp = dt * psi_bar * b_vec[k];
            for m in 0..n_slots {
                if slots[m].omega_prewarped[k] > 0.0 {
                    slots[m].p[k] -= pol_gamma[m] * dp;
                }
            }
        }
    } else if !lossless && *psi_sav != 0.0 {
        let psi_old = *psi_sav;
        *psi_sav = psi_old * sav_loss_decay;
        diss_sav = 0.5 * (1.0 - sav_loss_decay * sav_loss_decay).max(0.0) * psi_old * psi_old;
    }
    (sl1, highest_live, max_q, diss_sav)
}

/// Exact implicit-midpoint passive distributed broadcloth felt damper (`3-point Gauss-Legendre`
/// quadrature over the finite cloth flag width, preserving `Delta E + sum_q dt * R_q * v_mid^2 == 0`).
pub(crate) fn step_resistive_damper_slots(
    slots: &mut [ModalBank],
    damper_vel_norm: &[[f64; MAX_PARTIALS]; 3],
    n_act: usize,
    r_d_total: f64,
    dt: f64,
) -> f64 {
    if r_d_total <= 0.0 || n_act == 0 {
        return 0.0;
    }
    // 3-point Gauss-Legendre weights `[5/18, 8/18, 5/18]` summing to 1.0 over the cloth flag.
    const GL_W: [f64; 3] = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];
    let mut diss_total = 0.0_f64;
    for slot in slots.iter_mut() {
        for (q, &wq) in GL_W.iter().enumerate() {
            let r_q = r_d_total * wq;
            let phi_q = &damper_vel_norm[q];
            let mut v0 = 0.0_f64;
            let mut w_inv = 0.0_f64;
            for k in 0..n_act {
                if slot.omega_prewarped[k] > 0.0 {
                    let phi = phi_q[k];
                    v0 += phi * slot.p[k];
                    w_inv += phi * phi;
                }
            }
            if w_inv <= 1.0e-18 {
                continue;
            }
            let v_mid = v0 / (1.0 + 0.5 * dt * w_inv * r_q);
            let f_d = r_q * v_mid;
            for k in 0..n_act {
                if slot.omega_prewarped[k] > 0.0 {
                    slot.p[k] -= dt * f_d * phi_q[k];
                }
            }
            diss_total += dt * r_q * v_mid * v_mid;
        }
    }
    diss_total
}

/// Lean plucked multi-choir keyboard voice (`8'` dual-pol + optional staggered `4'` dual-pol)
/// powered strictly by live real-time [`PluckExciter`] and [`DiracJunction`] ports.
#[derive(Clone, Debug)]
pub(crate) struct PluckedKeyVoice {
    pub active: bool,
    pub key_down: bool,
    pub psi_sav: f64,
    pub main_slots: [ModalBank; 2],
    pub octave_slots: Option<[ModalBank; 2]>,
    main_diss_w: [Box<[f64]>; 2],
    oct_diss_w: Option<[Box<[f64]>; 2]>,
    pub main_pluck: PortExciter,
    pub octave_pluck: Option<PortExciter>,
    pub pluck_v_acc: ModalAccess,
    pub pluck_h_acc: ModalAccess,
    pub oct_v_acc: Option<ModalAccess>,
    pub oct_h_acc: Option<ModalAccess>,
    pub octave_active: bool,
    pub octave_stagger_left: usize,
    pub octave_pending: Option<(f64, f64, f64)>,
    pub damper_engage: f64,
    pub jack_fall_countdown: usize,
    pub jack_fall_armed: bool,
    pub jack_fall_gain_n: f64,
    pub pluck_beta_offset: f64,
}

impl PluckedKeyVoice {
    pub(crate) fn new(
        sc: &PluckedKeyScale,
        jack_fall_gain_n: f64,
        sr: f64,
    ) -> Result<Self, &'static str> {
        let main_slots = build_dual_pol_slots(&sc.main, sr)?;
        let main_diss_w = [
            compute_cayley_diss_weights(&main_slots[0], sr),
            compute_cayley_diss_weights(&main_slots[1], sr),
        ];
        let pluck_v_acc = build_pluck_access(&main_slots[0], &sc.main);
        let pluck_h_acc = build_pluck_access(&main_slots[1], &sc.main);
        let wire_radius_m = |choir: &PluckedChoirScale| -> f64 {
            let mu = 2.0 * choir.m_single_kg / choir.length_m.max(0.05);
            // Yellow brass bass (< C3 ~ 128 Hz): 8500 kg/m^3; historical iron treble: 7800 kg/m^3.
            let rho = if choir.part_freqs_hz[0] < 128.0 {
                8_500.0
            } else {
                7_800.0
            };
            (mu / (PI * rho)).sqrt().clamp(8.0e-5, 1.5e-3)
        };
        let main_pluck = PortExciter::PluckExciter(
            PluckExciter::new(
                sc.main.pluck_stiffness_k,
                sc.main.pluck_damping_c,
                sc.main.pluck_slip_force_n,
                sc.main.pluck_angle_rad,
            )
            .with_slip_width_m(sc.main.pluck_tip_width_m)
            .with_tip_mass_kg(2.0e-5)
            .with_string_radius_m(wire_radius_m(&sc.main))
            .with_friction(0.30, 0.20)
            .with_contact_stiffness_hertz(1.5e8)
            .with_bevel_angle_rad(0.55),
        );
        let (octave_slots, oct_diss_w, octave_pluck, oct_v_acc, oct_h_acc) =
            if let Some(ref oc) = sc.octave {
                let os = build_dual_pol_slots(oc, sr)?;
                let odw = [
                    compute_cayley_diss_weights(&os[0], sr),
                    compute_cayley_diss_weights(&os[1], sr),
                ];
                let ov = build_pluck_access(&os[0], oc);
                let oh = build_pluck_access(&os[1], oc);
                let op = PortExciter::PluckExciter(
                    PluckExciter::new(
                        oc.pluck_stiffness_k,
                        oc.pluck_damping_c,
                        oc.pluck_slip_force_n,
                        oc.pluck_angle_rad,
                    )
                    .with_slip_width_m(oc.pluck_tip_width_m)
                    .with_tip_mass_kg(1.5e-5)
                    .with_string_radius_m(wire_radius_m(oc))
                    .with_friction(0.30, 0.20)
                    .with_contact_stiffness_hertz(1.5e8)
                    .with_bevel_angle_rad(0.55),
                );
                (Some(os), Some(odw), Some(op), Some(ov), Some(oh))
            } else {
                (None, None, None, None, None)
            };
        Ok(Self {
            active: false,
            key_down: false,
            psi_sav: 0.0,
            main_slots,
            octave_slots,
            main_diss_w,
            oct_diss_w,
            main_pluck,
            octave_pluck,
            pluck_v_acc,
            pluck_h_acc,
            oct_v_acc,
            oct_h_acc,
            octave_active: false,
            octave_stagger_left: 0,
            octave_pending: None,
            damper_engage: 1.0,
            jack_fall_countdown: 0,
            jack_fall_armed: false,
            jack_fall_gain_n,
            pluck_beta_offset: 0.0,
        })
    }

    pub(crate) fn prepare(&mut self, sr: f64) -> Result<(), &'static str> {
        for (s, w) in self.main_slots.iter_mut().zip(self.main_diss_w.iter_mut()) {
            s.prepare(sr)?;
            refresh_cayley_diss_weights(s, w, sr);
        }
        if let (Some(os), Some(ow)) = (self.octave_slots.as_mut(), self.oct_diss_w.as_mut()) {
            for (s, w) in os.iter_mut().zip(ow.iter_mut()) {
                s.prepare(sr)?;
                refresh_cayley_diss_weights(s, w, sr);
            }
        }
        Ok(())
    }

    pub(crate) fn reset(&mut self) {
        self.active = false;
        self.key_down = false;
        self.psi_sav = 0.0;
        for s in &mut self.main_slots {
            s.reset();
        }
        if let Some(ref mut os) = self.octave_slots {
            for s in os.iter_mut() {
                s.reset();
            }
        }
        self.main_pluck.reset();
        if let Some(ref mut op) = self.octave_pluck {
            op.reset();
        }
        self.octave_active = false;
        self.octave_stagger_left = 0;
        self.octave_pending = None;
        self.damper_engage = 1.0;
        self.jack_fall_countdown = 0;
        self.jack_fall_armed = false;
    }

    pub(crate) fn set_lossless_audit(&mut self, enabled: bool) {
        for s in &mut self.main_slots {
            s.set_lossless_audit(enabled);
        }
        if let Some(ref mut os) = self.octave_slots {
            for s in os.iter_mut() {
                s.set_lossless_audit(enabled);
            }
        }
        self.main_pluck.set_lossless_audit(enabled);
        if let Some(ref mut op) = self.octave_pluck {
            op.set_lossless_audit(enabled);
        }
    }

    pub(crate) fn set_pitch_ratio(&mut self, ratio: f64, sr: f64) {
        for (s, w) in self.main_slots.iter_mut().zip(self.main_diss_w.iter_mut()) {
            s.set_pitch_ratio(ratio);
            refresh_cayley_diss_weights(s, w, sr);
        }
        if let (Some(os), Some(ow)) = (self.octave_slots.as_mut(), self.oct_diss_w.as_mut()) {
            for (s, w) in os.iter_mut().zip(ow.iter_mut()) {
                s.set_pitch_ratio(ratio);
                refresh_cayley_diss_weights(s, w, sr);
            }
        }
    }

    pub(crate) fn apply_decay_scale(&mut self, sc: &PluckedKeyScale, decay_scale: f64, sr: f64) {
        apply_choir_decay_scale(&mut self.main_slots, &sc.main, decay_scale, sr);
        for (s, w) in self.main_slots.iter().zip(self.main_diss_w.iter_mut()) {
            refresh_cayley_diss_weights(s, w, sr);
        }
        if let (Some(os), Some(oc), Some(ow)) = (
            self.octave_slots.as_mut(),
            sc.octave.as_deref(),
            self.oct_diss_w.as_mut(),
        ) {
            apply_choir_decay_scale(os, oc, decay_scale, sr);
            for (s, w) in os.iter().zip(ow.iter_mut()) {
                refresh_cayley_diss_weights(s, w, sr);
            }
        }
    }

    pub(crate) fn update_pluck_position_in_place(&mut self, sc: &PluckedKeyScale, beta_offset: f64) {
        if (self.pluck_beta_offset - beta_offset).abs() <= 1e-9 {
            return;
        }
        self.pluck_beta_offset = beta_offset;
        let b8 = (sc.main.pluck_beta + beta_offset).clamp(0.06, 0.44);
        update_pluck_access(&mut self.pluck_v_acc, &self.main_slots[0], &sc.main, b8);
        update_pluck_access(&mut self.pluck_h_acc, &self.main_slots[1], &sc.main, b8);
        if let (Some(oc), Some(os), Some(ov), Some(oh)) = (
            sc.octave.as_deref(),
            self.octave_slots.as_ref(),
            self.oct_v_acc.as_mut(),
            self.oct_h_acc.as_mut(),
        ) {
            let b4 = (oc.pluck_beta + beta_offset).clamp(0.08, 0.45);
            update_pluck_access(ov, &os[0], oc, b4);
            update_pluck_access(oh, &os[1], oc, b4);
        }
    }

    pub(crate) fn note_on(
        &mut self,
        sc: &PluckedKeyScale,
        vel_norm: f64,
        enable_octave: bool,
        mods: &KeyboardMacroMods,
        sr: f64,
    ) {
        let vn = vel_norm.clamp(0.05, 1.0);
        // Authentic baroque velocity contour: quill voicing governs slip load (~3.5 dB range).
        let slip_contour = 0.76 + 0.34 * vn.powf(0.85);
        // Crisp crow-quill/delrin upward jack travel (~1.6..3.2 ms).
        let draw_time_s = (0.0034 - 0.0017 * vn).clamp(0.0014, 0.0042);

        let k_q = (sc.main.pluck_stiffness_k * mods.felt_stiff_scale).clamp(40.0, 2500.0);
        let c_q = (sc.main.pluck_damping_c * mods.hyst_scale).clamp(0.0, 0.35);
        let slip_8 = sc.main.pluck_slip_force_n * slip_contour;
        let est_travel_8 = slip_8 * (1.0 / k_q + 0.0016);
        let pull_vel_8 = (est_travel_8 / draw_time_s).clamp(0.18, 3.2);

        let w_v0 = self.main_slots[0].current_port_displacement(&self.pluck_v_acc);
        let w_h0 = self.main_slots[1].current_port_displacement(&self.pluck_h_acc);
        let (sin_a, cos_a) = sc.main.pluck_angle_rad.sin_cos();
        if let PortExciter::PluckExciter(ref mut pl) = self.main_pluck {
            pl.stiffness_k = k_q;
            pl.damping_c = c_q;
            pl.trigger(pull_vel_8, sc.main.pluck_angle_rad, slip_8);
            pl.finger_pos_m = cos_a * w_v0 + sin_a * w_h0;
        }

        if enable_octave && let Some(ref oc) = sc.octave {
            let k_q4 = (oc.pluck_stiffness_k * mods.felt_stiff_scale).clamp(40.0, 2500.0);
            let c_q4 = (oc.pluck_damping_c * mods.hyst_scale).clamp(0.0, 0.35);
            let slip_4 = oc.pluck_slip_force_n * slip_contour;
            let est_travel_4 = slip_4 * (1.0 / k_q4 + 0.0015);
            let pull_vel_4 = (est_travel_4 / (draw_time_s * 0.92)).clamp(0.18, 3.2);
            if let Some(PortExciter::PluckExciter(ref mut pl4)) = self.octave_pluck {
                pl4.stiffness_k = k_q4;
                pl4.damping_c = c_q4;
            }
            self.octave_stagger_left = (oc.stagger_s * sr).round() as usize;
            self.octave_pending = Some((pull_vel_4, oc.pluck_angle_rad, slip_4));
            self.octave_active = true;
        } else {
            self.octave_pending = None;
            self.octave_stagger_left = 0;
        }

        self.damper_engage = 0.0;
        self.jack_fall_armed = false;
        self.jack_fall_countdown = 0;
        self.active = true;
        self.key_down = true;
    }

    pub(crate) fn note_off(&mut self, sr: f64) {
        if self.key_down {
            self.key_down = false;
            self.jack_fall_armed = true;
            self.jack_fall_countdown = (0.014 * sr).round() as usize;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step(
        &mut self,
        sc: &PluckedKeyScale,
        board: &mut ModalBank,
        board_all_active: bool,
        pedal_hold: bool,
        damper_slew: f64,
        dt: f64,
        lossless: bool,
        mods: &KeyboardMacroMods,
        counters: &mut PrimitiveUsageCounters,
    ) -> PluckedStepResult {
        let mut res = PluckedStepResult::default();
        if !self.active {
            return res;
        }
        let target_damp = if self.key_down || pedal_hold { 0.0 } else { 1.0 };
        self.damper_engage += (target_damp - self.damper_engage) * damper_slew;
        if self.jack_fall_armed {
            if self.jack_fall_countdown == 0 {
                self.jack_fall_armed = false;
                if !lossless && !pedal_hold && !self.key_down {
                    res.jack_fall_impulse_n = self.jack_fall_gain_n * mods.action_wood_scale;
                }
            } else {
                self.jack_fall_countdown -= 1;
            }
        }

        // 1. Live PluckExciter draw or exact Cayley free evolution on 8' choir.
        let mut main_engaged = false;
        if let PortExciter::PluckExciter(ref mut pl) = self.main_pluck {
            if pl.engaged {
                let (s0, s1) = self.main_slots.split_at_mut(1);
                let (fv_p, fh_p) = pl.step_dual_pol(
                    &mut s0[0],
                    &self.pluck_v_acc,
                    &mut s1[0],
                    &self.pluck_h_acc,
                    dt,
                );
                res.dissipated_j +=
                    s0[0].midpoint_dissipation_j(dt) + s1[0].midpoint_dissipation_j(dt);
                res.external_work_j += dt
                    * (fv_p * s0[0].gather_port_velocity(&self.pluck_v_acc)
                        + fh_p * s1[0].gather_port_velocity(&self.pluck_h_acc));
                main_engaged = pl.engaged;
            } else {
                res.dissipated_j += step_cayley_bank_fast(
                    &mut self.main_slots[0],
                    &self.main_diss_w[0],
                    lossless,
                );
                res.dissipated_j += step_cayley_bank_fast(
                    &mut self.main_slots[1],
                    &self.main_diss_w[1],
                    lossless,
                );
            }
        }

        // 2. Staggered 4' octave choir trigger and stepping.
        let mut oct_engaged = false;
        if let Some((v_pull4, ang4, slip4)) = self.octave_pending {
            if self.octave_stagger_left == 0 {
                self.octave_pending = None;
                if let (
                    Some(os),
                    Some(PortExciter::PluckExciter(pl4)),
                    Some(ov),
                    Some(oh),
                ) = (
                    &self.octave_slots,
                    &mut self.octave_pluck,
                    &self.oct_v_acc,
                    &self.oct_h_acc,
                ) {
                    let wv = os[0].current_port_displacement(ov);
                    let wh = os[1].current_port_displacement(oh);
                    let (sa, ca) = ang4.sin_cos();
                    pl4.trigger(v_pull4, ang4, slip4);
                    pl4.finger_pos_m = ca * wv + sa * wh;
                }
            } else {
                self.octave_stagger_left -= 1;
            }
        }
        if self.octave_active
            && let (
                Some(os),
                Some(ow),
                Some(PortExciter::PluckExciter(pl4)),
                Some(ov),
                Some(oh),
            ) = (
                &mut self.octave_slots,
                &self.oct_diss_w,
                &mut self.octave_pluck,
                &self.oct_v_acc,
                &self.oct_h_acc,
            )
        {
            if pl4.engaged {
                let (s0, s1) = os.split_at_mut(1);
                let (fv_p, fh_p) = pl4.step_dual_pol(&mut s0[0], ov, &mut s1[0], oh, dt);
                res.dissipated_j +=
                    s0[0].midpoint_dissipation_j(dt) + s1[0].midpoint_dissipation_j(dt);
                res.external_work_j += dt
                    * (fv_p * s0[0].gather_port_velocity(ov)
                        + fh_p * s1[0].gather_port_velocity(oh));
                oct_engaged = pl4.engaged;
            } else {
                res.dissipated_j += step_cayley_bank_fast(&mut os[0], &ow[0], lossless);
                res.dissipated_j += step_cayley_bank_fast(&mut os[1], &ow[1], lossless);
            }
        }

        // 3. Kirchhoff-Carrier SAV tension modulation on primary 8' choir.
        let (_, _, _, diss_sav) = step_kirchhoff_sav_cayley(
            &mut self.main_slots,
            &mut self.psi_sav,
            &sc.pol_gamma,
            sc.main.sqrt_m_single,
            sc.sav_sqrt_eal,
            sc.sav_loss_decay,
            &sc.main.part_inv_omega0,
            &sc.main.slope_k,
            sc.main.n_partials,
            dt,
            lossless,
            mods.sav_scale,
            counters,
        );
        res.dissipated_j += diss_sav;

        // 4. Lossless 2-way DiracJunction bridge coupling (8' bridge + dedicated 4' bridge).
        res.fv += couple_choir_bridge_axis(
            &mut self.main_slots,
            &sc.pol_gamma,
            &sc.main.bridge_phi_norm,
            &sc.sb_coupling,
            sc.sb_inv_mass,
            board_all_active,
            board,
            sc.main.n_partials,
            dt,
            counters,
        );
        if sc.has_horiz_pol {
            res.fh += couple_choir_bridge_axis(
                &mut self.main_slots,
                &sc.pol_horiz,
                &sc.main.bridge_phi_norm,
                &sc.sb_coupling_h,
                sc.sb_inv_mass_h,
                board_all_active,
                board,
                sc.main.n_partials,
                dt,
                counters,
            );
        }
        if self.octave_active
            && let (Some(os), Some(oc)) = (self.octave_slots.as_mut(), sc.octave.as_deref())
        {
            res.fv += couple_choir_bridge_axis(
                os,
                &sc.pol_gamma,
                &oc.bridge_phi_norm,
                &sc.sb_coupling_oct,
                sc.sb_inv_mass_oct,
                board_all_active,
                board,
                oc.n_partials,
                dt,
                counters,
            );
            if sc.has_horiz_pol_oct {
                res.fh += couple_choir_bridge_axis(
                    os,
                    &sc.pol_horiz,
                    &oc.bridge_phi_norm,
                    &sc.sb_coupling_oct_h,
                    sc.sb_inv_mass_oct_h,
                    board_all_active,
                    board,
                    oc.n_partials,
                    dt,
                    counters,
                );
            }
        }

        // 5. Exact implicit-midpoint passive resistive jack-felt cloth damper on key release.
        if !lossless && !main_engaged && self.damper_engage > 1.0e-5 {
            let damp_sq = self.damper_engage * self.damper_engage;
            res.dissipated_j += step_resistive_damper_slots(
                &mut self.main_slots,
                &sc.main.damper_vel_norm,
                sc.main.n_partials,
                sc.main.damper_resistance_ns_m * damp_sq,
                dt,
            );
            if self.octave_active
                && !oct_engaged
                && let (Some(os), Some(oc)) = (self.octave_slots.as_mut(), sc.octave.as_deref())
            {
                res.dissipated_j += step_resistive_damper_slots(
                    os,
                    &oc.damper_vel_norm,
                    oc.n_partials,
                    oc.damper_resistance_ns_m * damp_sq,
                    dt,
                );
            }
        }

        // 6. Auto-sleep damped voices below -180 dB (relative Gate-G3 drift < 1e-14 << 1e-10).
        if !lossless
            && !self.key_down
            && !main_engaged
            && !oct_engaged
            && self.octave_pending.is_none()
            && !self.jack_fall_armed
        {
            let (e_lin, e_nl) = self.energies();
            if e_lin + e_nl < 1.0e-18 {
                self.active = false;
                self.octave_active = false;
            }
        }
        res
    }

    pub(crate) fn energies(&self) -> (f64, f64) {
        let mut lin = self.main_slots[0].hamiltonian_energy_j()
            + self.main_slots[1].hamiltonian_energy_j();
        if let Some(ref os) = self.octave_slots {
            lin += os[0].hamiltonian_energy_j() + os[1].hamiltonian_energy_j();
        }
        (lin, 0.5 * self.psi_sav * self.psi_sav)
    }

    pub(crate) fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.main_pluck.usage_counters();
        c.merge(self.main_slots[0].usage_counters());
        c.merge(self.main_slots[1].usage_counters());
        if let Some(ref op) = self.octave_pluck {
            c.merge(op.usage_counters());
        }
        if let Some(ref os) = self.octave_slots {
            c.merge(os[0].usage_counters());
            c.merge(os[1].usage_counters());
        }
        c
    }
}

fn compute_cayley_diss_weights(bank: &ModalBank, sr: f64) -> Box<[f64]> {
    let mut w = vec![0.0_f64; bank.padded_len].into_boxed_slice();
    refresh_cayley_diss_weights(bank, &mut w, sr);
    w
}

fn refresh_cayley_diss_weights(bank: &ModalBank, out: &mut [f64], sr: f64) {
    let dt = 1.0 / sr;
    let n = bank.padded_len.min(out.len());
    for k in 0..n {
        let sig = bank.sigma_eff[k];
        out[k] = if bank.omega_prewarped[k] > 0.0 && sig > 0.0 {
            0.5 * (-(-2.0 * sig * dt).exp_m1())
        } else {
            0.0
        };
    }
}

#[inline]
fn step_cayley_bank_fast(bank: &mut ModalBank, diss_w: &[f64], lossless: bool) -> f64 {
    let diss = if !lossless {
        let n = bank.active_modes.min(diss_w.len());
        weighted_energy_f64(bank.simd_level(), &diss_w[..n], &bank.q[..n], &bank.p[..n])
    } else {
        0.0
    };
    bank.step_exact_simd(None);
    diss
}

fn build_dual_pol_slots(
    choir: &PluckedChoirScale,
    sr: f64,
) -> Result<[ModalBank; 2], &'static str> {
    let make_slot = |pol_idx: usize| -> Result<ModalBank, &'static str> {
        let freqs: Vec<f64> = choir.part_freqs_hz[..choir.n_partials]
            .iter()
            .map(|&f| f * choir.det_mult[pol_idx])
            .collect();
        let pol_sc = if pol_idx == 1 {
            choir.horiz_decay_ratio
        } else {
            1.0
        };
        let sigmas: Vec<f64> = choir.part_sigma[..choir.n_partials]
            .iter()
            .map(|&s| s * pol_sc)
            .collect();
        ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: freqs,
                sigma_s_inv: sigmas,
                inv_mass: vec![1.0 / choir.m_single_kg; choir.n_partials],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sr,
        )
    };
    Ok([make_slot(0)?, make_slot(1)?])
}

fn apply_choir_decay_scale(
    slots: &mut [ModalBank; 2],
    choir: &PluckedChoirScale,
    decay_scale: f64,
    sr: f64,
) {
    for (m, slot) in slots.iter_mut().enumerate() {
        let pol_sc = if m == 1 { choir.horiz_decay_ratio } else { 1.0 };
        for k in 0..choir.n_partials {
            slot.sigma_s_inv[k] = choir.part_sigma[k] * pol_sc * decay_scale;
        }
        let _ = slot.prepare(sr);
    }
}

fn build_pluck_access(bank: &ModalBank, choir: &PluckedChoirScale) -> ModalAccess {
    let mut raw_phi = vec![0.0_f64; choir.n_partials];
    for (k_idx, slot) in raw_phi.iter_mut().enumerate() {
        let k = (k_idx + 1) as f64;
        let arg_w = (k * PI * choir.pluck_tip_width_m / (2.0 * choir.length_m)).min(2.8);
        let sinc = if arg_w.abs() < 1e-6 {
            1.0
        } else {
            arg_w.sin() / arg_w
        };
        *slot = (k * PI * choir.pluck_beta).sin() * sinc;
    }
    ModalAccess::from_shapes(&raw_phi, bank)
}

fn update_pluck_access(
    acc: &mut ModalAccess,
    bank: &ModalBank,
    choir: &PluckedChoirScale,
    beta: f64,
) {
    acc.phi.fill(0.0);
    let mut eff = 0.0_f64;
    let n = choir.n_partials.min(bank.padded_len).min(acc.phi.len());
    for k_idx in 0..n {
        if bank.omega_prewarped[k_idx] <= 0.0 {
            continue;
        }
        let k = (k_idx + 1) as f64;
        let arg_w = (k * PI * choir.pluck_tip_width_m / (2.0 * choir.length_m)).min(2.8);
        let sinc = if arg_w.abs() < 1e-6 {
            1.0
        } else {
            arg_w.sin() / arg_w
        };
        let s = (k * PI * beta).sin() * sinc * bank.inv_mass[k_idx].sqrt();
        acc.phi[k_idx] = s;
        eff += s * s;
    }
    acc.eff_inv_mass = eff;
}
