//! Closed-form MD-SAV Hunt-Crossley mallet, multi-point unilateral barrier bed,
//! and viscoelastic fingertip/plectrum pluck exciter.
//!
//! The 2-DOF piano hammer lives in [`crate::phs::exciter::piano_hammer`] and is re-exported here.

use crate::math::simd;
use crate::phs::exciter::van_walstijn_contact_guard;
use crate::phs::modal_bank::CoupledQuarticSav;
use crate::phs::{DiracJunction, ModalAccess, ModalBank, ModalDiscretization, SchurPortWorkspace};

pub use crate::phs::exciter::piano_hammer::{CROWN_QUAD_PTS, HammerAction2Dof};

/// Maximum simultaneous unilateral barrier contact points (snare wire bed / guitar frets).
pub const MAX_BARRIER_POINTS: usize = 16;

/// Closed-form dual-layer SI MD-SAV Hunt-Crossley mallet/stick/beater with
/// van Walstijn (2024) unilateral contact sign guard.
///
/// # Contact Potential & Passivity
/// Supports a single-layer (`core_stiffness_k == 0.0`, default) or strictly passive
/// dual-layer SI contact potential:
/// `V(delta) = K_outer / (p_outer + 1) * [delta]_+^(p_outer + 1)
///           + K_inner / (p_inner + 1) * [delta]_+^(p_inner + 1)`
/// with matching Hunt-Crossley nonlinear dissipation
/// `R_hc(delta) = eta_outer * K_outer * [delta]_+^p_outer + eta_inner * K_inner * [delta]_+^p_inner`,
/// sharing one exact SAV state `r = sqrt(2 * (V(delta) + C_0))` across soft outer wrap
/// (yarn/felt/nylon) and stiffer inner core (hardwood/rubber/composite).
#[derive(Clone, Debug)]
pub struct MalletContactSav {
    /// Mallet effective head mass (`kg`).
    pub mass_kg: f64,
    /// Mallet displacement `z_H` (`m`).
    pub pos_m: f64,
    /// Mallet velocity `v_H` (`m / s`).
    pub vel_m_s: f64,
    /// Outer-layer power-law contact stiffness `K_outer >= 0` (`N / m^p_outer`).
    pub stiffness_k: f64,
    /// Outer-layer contact exponent `p_outer >= 1.0` (e.g., `1.5` Hertzian, `2.5` felt).
    pub exponent_p: f64,
    /// Outer-layer Hunt-Crossley damping coefficient `eta_outer >= 0` (`s / m`, zero in lossless audit).
    pub damping_eta: f64,
    /// Optional inner-core power-law contact stiffness `K_inner >= 0` (`0.0` disables inner core).
    pub core_stiffness_k: f64,
    /// Optional inner-core contact exponent `p_inner >= 1.0` (default `1.5`).
    pub core_exponent_p: f64,
    /// Optional inner-core Hunt-Crossley damping `eta_inner >= 0` (`s / m`, default `0.0`).
    pub core_damping_eta: f64,
    /// Positivity shift `C_0 > 0`.
    pub shift_c0: f64,
    /// Scalar auxiliary variable `r = sqrt(2 * (V(delta) + C_0))`.
    pub r_sav: f64,
    /// Active strike flag.
    pub active: bool,
    /// Lossless Hamiltonian audit flag (zeros Hunt-Crossley `eta`).
    pub lossless_audit: bool,
    /// Step execution counter for Gate G9 verification.
    pub steps_executed: u64,
}

impl MalletContactSav {
    /// Creates an idle single-layer mallet exciter initialized on `r = sqrt(2 * C_0)`.
    ///
    /// Inner-core stiffness defaults to `0.0` so existing callers behave identically;
    /// chain [`Self::with_inner_core`] to enable dual-layer SI contact.
    pub fn new(mass_kg: f64, stiffness_k: f64, exponent_p: f64, damping_eta: f64) -> Self {
        let shift_c0 = 1e-12;
        Self {
            mass_kg: mass_kg.max(1e-5),
            pos_m: 0.0,
            vel_m_s: 0.0,
            stiffness_k: stiffness_k.max(0.0),
            exponent_p: exponent_p.max(1.0),
            damping_eta: damping_eta.max(0.0),
            core_stiffness_k: 0.0,
            core_exponent_p: 1.5,
            core_damping_eta: 0.0,
            shift_c0,
            r_sav: (2.0 * shift_c0).sqrt(),
            active: false,
            lossless_audit: false,
            steps_executed: 0,
        }
    }

    /// Builder configuring an optional strictly passive inner-core SI contact layer.
    #[inline]
    pub fn with_inner_core(
        mut self,
        core_stiffness_k: f64,
        core_exponent_p: f64,
        core_damping_eta: f64,
    ) -> Self {
        self.set_inner_core(core_stiffness_k, core_exponent_p, core_damping_eta);
        self
    }

    /// Updates inner-core SI contact parameters in place without allocating.
    #[inline]
    pub fn set_inner_core(
        &mut self,
        core_stiffness_k: f64,
        core_exponent_p: f64,
        core_damping_eta: f64,
    ) {
        self.core_stiffness_k = if core_stiffness_k.is_finite() {
            core_stiffness_k.max(0.0)
        } else {
            0.0
        };
        self.core_exponent_p = if core_exponent_p.is_finite() {
            core_exponent_p.max(1.0)
        } else {
            1.5
        };
        self.core_damping_eta = if core_damping_eta.is_finite() {
            core_damping_eta.max(0.0)
        } else {
            0.0
        };
    }

    /// Launches the mallet on a non-contacting approach from `pos_m` at velocity `vel_m_s`.
    ///
    /// Always initializes `r_sav == sqrt(2 * shift_c0)` (zero phantom SAV energy) so rapid
    /// re-strikes against an already-displaced surface (`pos_m > 0`) never inject spurious
    /// contact potential. Use [`Self::strike_surface`] when launching with a known surface
    /// displacement `surface_disp_m` (handles both non-contacting and pre-indented starts).
    pub fn strike(&mut self, pos_m: f64, vel_m_s: f64) {
        self.strike_surface(pos_m, vel_m_s, pos_m);
    }

    /// Launches the mallet at `pos_m` with velocity `vel_m_s` against a resonator surface
    /// currently displaced at `surface_disp_m`.
    ///
    /// Initializes `r_sav` strictly from actual non-negative contact indentation
    /// `delta = (pos_m - surface_disp_m).max(0.0)`, guaranteeing `r_sav == sqrt(2 * shift_c0)`
    /// whenever `pos_m <= surface_disp_m`.
    pub fn strike_surface(&mut self, pos_m: f64, vel_m_s: f64, surface_disp_m: f64) {
        self.pos_m = pos_m;
        self.vel_m_s = vel_m_s;
        let delta = (pos_m - surface_disp_m).max(0.0);
        let v = self.potential(delta);
        self.r_sav = (2.0 * (v + self.shift_c0)).sqrt();
        self.active = true;
    }

    /// Resets mallet position, velocity, and SAV state without allocating.
    pub fn reset(&mut self) {
        self.pos_m = 0.0;
        self.vel_m_s = 0.0;
        self.r_sav = (2.0 * self.shift_c0).sqrt();
        self.active = false;
    }

    /// Exact dual-layer elastic contact potential `V(delta) >= 0` (J).
    #[inline]
    pub fn potential(&self, delta: f64) -> f64 {
        if delta <= 0.0 {
            return 0.0;
        }
        let v_outer = (self.stiffness_k / (self.exponent_p + 1.0))
            * delta.powf(self.exponent_p + 1.0);
        let v_inner = if self.core_stiffness_k > 0.0 {
            (self.core_stiffness_k / (self.core_exponent_p + 1.0))
                * delta.powf(self.core_exponent_p + 1.0)
        } else {
            0.0
        };
        v_outer + v_inner
    }

    /// Exact dual-layer elastic contact force `V'(delta) >= 0` (N).
    #[inline]
    pub fn elastic_force(&self, delta: f64) -> f64 {
        if delta <= 0.0 {
            return 0.0;
        }
        let f_outer = self.stiffness_k * delta.powf(self.exponent_p);
        let f_inner = if self.core_stiffness_k > 0.0 {
            self.core_stiffness_k * delta.powf(self.core_exponent_p)
        } else {
            0.0
        };
        f_outer + f_inner
    }

    /// Passive Hunt-Crossley nonlinear contact resistance `R_hc(delta) >= 0` (`N * s / m`).
    #[inline]
    pub fn hunt_crossley_resistance(&self, delta: f64) -> f64 {
        if self.lossless_audit || delta <= 0.0 {
            return 0.0;
        }
        let r_outer = self.damping_eta * self.stiffness_k * delta.powf(self.exponent_p);
        let r_inner = if self.core_stiffness_k > 0.0 && self.core_damping_eta > 0.0 {
            self.core_damping_eta * self.core_stiffness_k * delta.powf(self.core_exponent_p)
        } else {
            0.0
        };
        r_outer + r_inner
    }

    /// Evaluates dual-layer SAV gradient `g_star = V'(delta) / sqrt(2*(V(delta)+C_0))` and
    /// passive Hunt-Crossley resistance `r_hc` for predicted indentation `delta`.
    #[inline]
    pub fn sav_gradient_and_damping(&self, delta: f64) -> (f64, f64) {
        if delta <= 0.0 {
            return (0.0, 0.0);
        }
        let v_p = self.potential(delta);
        let dv = self.elastic_force(delta);
        let g_star = dv / (2.0 * (v_p + self.shift_c0)).sqrt();
        let r_hc = self.hunt_crossley_resistance(delta);
        (g_star, r_hc)
    }

    /// Advances one closed-form MD-SAV step coupled to `bank` at `access` (zero Newton iterations).
    pub fn step_contact_modal(
        &mut self,
        bank: &mut ModalBank,
        access: &ModalAccess,
        dt: f64,
    ) -> f64 {
        self.step_contact_modal_with_dissipation(bank, access, dt).0
    }

    /// Advances one closed-form MD-SAV step returning `(contact_force_n, dissipated_j)`.
    ///
    /// `dissipated_j` sums exact physical Hunt-Crossley contact dissipation
    /// `dt * r_hc * v_rel_mid^2` plus exact modal bank dissipation `bank.midpoint_dissipation_j(dt)`
    /// (`0.0` in lossless audit, never back-solved from `E_before - E_after`).
    pub fn step_contact_modal_with_dissipation(
        &mut self,
        bank: &mut ModalBank,
        access: &ModalAccess,
        dt: f64,
    ) -> (f64, f64) {
        self.steps_executed += 1;
        let h = 0.5 * dt;
        let w_s_n = bank.current_port_displacement(access);
        bank.predict_midpoint_simd(dt);
        let v_s0 = bank.gather_port_velocity(access);
        let y_s = bank.port_mobility(access, access);

        let delta_pred = (self.pos_m + h * self.vel_m_s) - (w_s_n + h * v_s0);
        let (mut g_star, mut r_hc) = self.sav_gradient_and_damping(delta_pred);

        let inv_m = 1.0 / self.mass_kg;
        let m_eff = inv_m + y_s;
        let v_rel_0 = self.vel_m_s - v_s0;
        let v_rel_mid = (v_rel_0 - h * m_eff * g_star * self.r_sav)
            / (1.0 + h * m_eff * (h * g_star * g_star + r_hc));
        let r_mid = self.r_sav + h * g_star * v_rel_mid;
        let mut f_bar = g_star * r_mid + r_hc * v_rel_mid;

        if !self.lossless_audit
            && (!van_walstijn_contact_guard(delta_pred, self.r_sav, r_mid, self.shift_c0)
                || f_bar < 0.0)
        {
            g_star = 0.0;
            r_hc = 0.0;
            f_bar = 0.0;
        }
        let v_rel_final = if g_star == 0.0 && r_hc == 0.0 {
            v_rel_0
        } else {
            v_rel_mid
        };
        self.r_sav += dt * g_star * v_rel_final;
        let v_h_new = self.vel_m_s - dt * inv_m * f_bar;
        self.pos_m += 0.5 * dt * (v_h_new + self.vel_m_s);
        self.vel_m_s = v_h_new;
        bank.scatter_and_reflect_simd(access, f_bar, dt);
        let hc_diss = if self.lossless_audit {
            0.0
        } else {
            dt * r_hc * v_rel_final * v_rel_final
        };
        let total_diss = hc_diss + bank.midpoint_dissipation_j(dt);
        (f_bar, total_diss)
    }

    /// Stored mallet kinetic + SAV contact potential energy (J).
    #[inline]
    pub fn hamiltonian_energy_j(&self) -> f64 {
        0.5 * self.mass_kg * self.vel_m_s * self.vel_m_s + 0.5 * self.r_sav * self.r_sav
    }
}

/// Multi-point unilateral barrier collision bed (snare wire bed / guitar frets) using SAV.
#[derive(Clone, Debug)]
pub struct UnilateralBarrierBedSav {
    /// Active barrier point count (`<= MAX_BARRIER_POINTS`).
    pub n_points: usize,
    /// Barrier clearance offsets `b_j` (`m`).
    pub clearance_m: [f64; MAX_BARRIER_POINTS],
    /// Contact stiffness `K_j >= 0` at each point.
    pub stiffness_k: [f64; MAX_BARRIER_POINTS],
    /// Contact exponent `p_j >= 1.0`.
    pub exponent_p: [f64; MAX_BARRIER_POINTS],
    /// Hunt-Crossley damping `eta_j >= 0` (`0` in lossless audit).
    pub damping_eta: [f64; MAX_BARRIER_POINTS],
    /// Optional compliant wire mass (`0.0` denotes a rigid fret barrier).
    pub wire_mass_kg: [f64; MAX_BARRIER_POINTS],
    /// Compliant wire natural angular frequency (`rad / s`).
    pub wire_omega: [f64; MAX_BARRIER_POINTS],
    /// Compliant wire modal damping (`s^-1`).
    pub wire_sigma: [f64; MAX_BARRIER_POINTS],
    /// Wire displacement state `w_wire[j]` (`m`).
    pub wire_pos: [f64; MAX_BARRIER_POINTS],
    /// Wire velocity state `v_wire[j]` (`m / s`).
    pub wire_vel: [f64; MAX_BARRIER_POINTS],
    /// Positivity shift `C_0 > 0`.
    pub shift_c0: f64,
    /// Shared bed SAV scalar `r = sqrt(2 * (V_bed + C_0))`.
    pub r_sav: f64,
    /// Lossless Hamiltonian audit flag.
    pub lossless_audit: bool,
    /// Step execution counter for Gate G9 verification.
    pub steps_executed: u64,
    ws: Box<SchurPortWorkspace>,
}

struct BedGradientEval {
    v_w0: [f64; MAX_BARRIER_POINTS],
    y_w: [f64; MAX_BARRIER_POINTS],
    delta_pred: [f64; MAX_BARRIER_POINTS],
    g: [f64; MAX_BARRIER_POINTS],
    r_hc: [f64; MAX_BARRIER_POINTS],
}

impl UnilateralBarrierBedSav {
    /// Creates a unilateral barrier bed with `n_points <= MAX_BARRIER_POINTS`.
    pub fn new(n_points: usize, stiffness_k: f64, exponent_p: f64, damping_eta: f64) -> Self {
        let count = n_points.min(MAX_BARRIER_POINTS);
        let shift_c0 = 1e-12;
        Self {
            n_points: count,
            clearance_m: [0.0; MAX_BARRIER_POINTS],
            stiffness_k: [stiffness_k.max(0.0); MAX_BARRIER_POINTS],
            exponent_p: [exponent_p.max(1.0); MAX_BARRIER_POINTS],
            damping_eta: [damping_eta.max(0.0); MAX_BARRIER_POINTS],
            wire_mass_kg: [0.0; MAX_BARRIER_POINTS],
            wire_omega: [0.0; MAX_BARRIER_POINTS],
            wire_sigma: [0.0; MAX_BARRIER_POINTS],
            wire_pos: [0.0; MAX_BARRIER_POINTS],
            wire_vel: [0.0; MAX_BARRIER_POINTS],
            shift_c0,
            r_sav: (2.0 * shift_c0).sqrt(),
            lossless_audit: false,
            steps_executed: 0,
            ws: Box::new(SchurPortWorkspace::new(count)),
        }
    }

    /// Configures point `idx` as a compliant snare wire oscillator.
    pub fn set_compliant_wire(&mut self, idx: usize, mass_kg: f64, freq_hz: f64, sigma: f64) {
        if idx < self.n_points {
            self.wire_mass_kg[idx] = mass_kg.max(1e-6);
            self.wire_omega[idx] = std::f64::consts::TAU * freq_hz.max(1.0);
            self.wire_sigma[idx] = sigma.max(0.0);
        }
    }

    /// Resets dynamic wire and SAV states without allocation.
    pub fn reset(&mut self) {
        self.wire_pos = [0.0; MAX_BARRIER_POINTS];
        self.wire_vel = [0.0; MAX_BARRIER_POINTS];
        self.r_sav = (2.0 * self.shift_c0).sqrt();
    }

    /// Advances one simultaneous multi-point SAV collision step against `bank`.
    pub fn step_bed_modal(
        &mut self,
        bank: &mut ModalBank,
        accesses: &[ModalAccess],
        dt: f64,
    ) -> f64 {
        self.steps_executed += 1;
        let p = self.n_points.min(accesses.len()).min(MAX_BARRIER_POINTS);
        if p == 0 {
            bank.step_exact_simd(None);
            return 0.0;
        }
        let h = 0.5 * dt;
        let mut w_bank_n = [0.0_f64; MAX_BARRIER_POINTS];
        for i in 0..p {
            w_bank_n[i] = bank.current_port_displacement(&accesses[i]);
        }
        bank.predict_midpoint_simd(dt);
        let BedGradientEval {
            v_w0,
            y_w,
            delta_pred,
            mut g,
            r_hc,
        } = self.eval_bed_gradients(bank, accesses, &w_bank_n, p, dt);

        self.ws.clear(p);
        for i in 0..p {
            let v_b0 = bank.gather_port_velocity(&accesses[i]);
            let mut y_g = 0.0_f64;
            for j in 0..p {
                let y_ij = bank.port_mobility(&accesses[i], &accesses[j])
                    + if i == j { y_w[i] } else { 0.0 };
                self.ws.y_port[i][j] = y_ij;
                y_g += y_ij * g[j];
                self.ws.k_port[i][j] = -h * g[i] * g[j] - if i == j { r_hc[i] } else { 0.0 };
            }
            self.ws.w0[i] = (v_w0[i] - v_b0) - h * y_g * self.r_sav;
        }
        DiracJunction::solve_schur_ports(&mut self.ws, dt);

        let mut g_dot_v = 0.0_f64;
        for i in 0..p {
            g_dot_v += g[i] * self.ws.w_sol[i];
        }
        let r_mid = self.r_sav + h * g_dot_v;
        let mut total_f = 0.0_f64;
        for i in 0..p {
            let mut f_i = g[i] * r_mid + r_hc[i] * self.ws.w_sol[i];
            if !self.lossless_audit
                && (!van_walstijn_contact_guard(delta_pred[i], self.r_sav, r_mid, self.shift_c0)
                    || f_i < 0.0)
            {
                f_i = 0.0;
                g[i] = 0.0;
            }
            total_f += f_i;
            bank.scatter_midpoint_simd(&accesses[i], f_i, dt);
            if self.wire_mass_kg[i] > 0.0 {
                let v_mid_w = v_w0[i] - h * y_w[i] * f_i;
                let w_mid_w = self.wire_pos[i] + h * v_mid_w;
                self.wire_pos[i] = 2.0 * w_mid_w - self.wire_pos[i];
                self.wire_vel[i] = 2.0 * v_mid_w - self.wire_vel[i];
            }
        }
        let mut g_dot_final = 0.0_f64;
        for i in 0..p {
            g_dot_final += g[i] * self.ws.w_sol[i];
        }
        self.r_sav += dt * g_dot_final;
        bank.reflect_state_simd();
        total_f
    }

    /// Advances one simultaneous coupled 2-polarization [`CoupledQuarticSav`] + multi-point
    /// unilateral barrier collision step on `bank_v` while keeping `bank_h` coupled through
    /// the shared quartic axial-tension potential `V(q_v, q_h)`.
    ///
    /// Uses exact Sherman–Morrison elimination of `r_kc_mid` into the Schur mobility matrix so
    /// barrier/fret contact never bypasses or freezes Kirchhoff–Carrier SAV.
    /// Returns `(total_contact_force_n, modal_dissipated_j, barrier_hc_dissipated_j)`.
    pub fn step_bed_with_coupled_quartic_sav(
        &mut self,
        sav: &mut CoupledQuarticSav,
        bank_v: &mut ModalBank,
        bank_h: &mut ModalBank,
        accesses_v: &[ModalAccess],
        dt: f64,
    ) -> (f64, f64, f64) {
        debug_assert!(bank_v.nonlinear.is_none() && bank_h.nonlinear.is_none());
        debug_assert_ne!(bank_v.discretization, ModalDiscretization::ExactZoh);
        debug_assert_ne!(bank_h.discretization, ModalDiscretization::ExactZoh);
        let p = self.n_points.min(accesses_v.len()).min(MAX_BARRIER_POINTS);
        if p == 0 {
            let md = sav.step_dual_pol(bank_v, bank_h, dt);
            return (0.0, md, 0.0);
        }
        self.steps_executed += 1;
        let h = 0.5 * dt;
        let mut w_bank_n = [0.0_f64; MAX_BARRIER_POINTS];
        for i in 0..p {
            w_bank_n[i] = bank_v.current_port_displacement(&accesses_v[i]);
        }
        bank_v.predict_midpoint_simd(dt);
        bank_h.predict_midpoint_simd(dt);
        let (r_kc_old, s0, _m_gg, delta_kc) = sav.prepare_midpoint_gradients(bank_v, bank_h, dt);
        let r_0_hat = (r_kc_old + h * s0) / delta_kc;
        let sm_scale = (h * h) / delta_kc;

        let BedGradientEval {
            v_w0,
            y_w,
            delta_pred,
            mut g,
            mut r_hc,
        } = self.eval_bed_gradients(bank_v, accesses_v, &w_bank_n, p, dt);

        let level = bank_v.simd_level();
        let g_v = sav.vertical_gradient();
        let mut c_g = [0.0_f64; MAX_BARRIER_POINTS];
        let mut v_b0_tilde = [0.0_f64; MAX_BARRIER_POINTS];
        for i in 0..p {
            let n = bank_v
                .padded_len
                .min(g_v.len())
                .min(accesses_v[i].phi.len());
            c_g[i] = simd::dot3_f64(
                level,
                &g_v[..n],
                &accesses_v[i].phi[..n],
                &bank_v.inv_mid_denom[..n],
            );
            v_b0_tilde[i] = bank_v.gather_port_velocity(&accesses_v[i]) - h * c_g[i] * r_0_hat;
        }

        let mut y_tilde = [[0.0_f64; MAX_BARRIER_POINTS]; MAX_BARRIER_POINTS];
        for i in 0..p {
            for j in 0..p {
                y_tilde[i][j] = bank_v.port_mobility(&accesses_v[i], &accesses_v[j])
                    - sm_scale * c_g[i] * c_g[j]
                    + if i == j { y_w[i] } else { 0.0 };
            }
        }

        let mut f_out = [0.0_f64; MAX_BARRIER_POINTS];
        let mut active_port = [true; MAX_BARRIER_POINTS];
        for i in 0..p {
            if g[i] == 0.0 && r_hc[i] == 0.0 {
                active_port[i] = false;
            }
        }
        loop {
            self.ws.clear(p);
            for i in 0..p {
                let mut y_g = 0.0_f64;
                for j in 0..p {
                    self.ws.y_port[i][j] = y_tilde[i][j];
                    y_g += y_tilde[i][j] * g[j];
                    self.ws.k_port[i][j] = -h * g[i] * g[j] - if i == j { r_hc[i] } else { 0.0 };
                }
                self.ws.w0[i] = (v_w0[i] - v_b0_tilde[i]) - h * y_g * self.r_sav;
            }
            DiracJunction::solve_schur_ports(&mut self.ws, dt);

            let mut g_dot_v = 0.0_f64;
            for i in 0..p {
                g_dot_v += g[i] * self.ws.w_sol[i];
            }
            let r_bed_mid = self.r_sav + h * g_dot_v;
            let mut dropped_any = false;
            for i in 0..p {
                if !active_port[i] {
                    f_out[i] = 0.0;
                    continue;
                }
                let f_i = g[i] * r_bed_mid + r_hc[i] * self.ws.w_sol[i];
                if !self.lossless_audit
                    && (!van_walstijn_contact_guard(
                        delta_pred[i],
                        self.r_sav,
                        r_bed_mid,
                        self.shift_c0,
                    ) || f_i < 0.0)
                {
                    active_port[i] = false;
                    g[i] = 0.0;
                    r_hc[i] = 0.0;
                    f_out[i] = 0.0;
                    dropped_any = true;
                } else {
                    f_out[i] = f_i;
                }
            }
            if !dropped_any || !active_port[..p].iter().any(|&a| a) {
                break;
            }
        }

        let mut total_f = 0.0_f64;
        let mut barrier_hc_diss = 0.0_f64;
        let mut g_dot_final = 0.0_f64;
        let mut c_dot_f = 0.0_f64;
        for i in 0..p {
            let f_i = f_out[i];
            total_f += f_i;
            c_dot_f += c_g[i] * f_i;
            bank_v.scatter_midpoint_simd(&accesses_v[i], f_i, dt);
            if self.wire_mass_kg[i] > 0.0 {
                let v_mid_w = v_w0[i] - h * y_w[i] * f_i;
                let w_mid_w = self.wire_pos[i] + h * v_mid_w;
                self.wire_pos[i] = 2.0 * w_mid_w - self.wire_pos[i];
                self.wire_vel[i] = 2.0 * v_mid_w - self.wire_vel[i];
            }
            g_dot_final += g[i] * self.ws.w_sol[i];
            if !self.lossless_audit && active_port[i] {
                barrier_hc_diss += dt * r_hc[i] * self.ws.w_sol[i] * self.ws.w_sol[i];
            }
        }
        self.r_sav += dt * g_dot_final;
        let r_kc_mid = r_0_hat + sm_scale * c_dot_f;
        let modal_diss = sav.commit_midpoint_scatter(bank_v, bank_h, r_kc_mid, dt);
        (total_f, modal_diss, barrier_hc_diss)
    }

    fn eval_bed_gradients(
        &self,
        bank: &ModalBank,
        accesses: &[ModalAccess],
        w_bank_n: &[f64; MAX_BARRIER_POINTS],
        p: usize,
        dt: f64,
    ) -> BedGradientEval {
        let h = 0.5 * dt;
        let mut v_w0 = [0.0_f64; MAX_BARRIER_POINTS];
        let mut y_w = [0.0_f64; MAX_BARRIER_POINTS];
        let mut delta_pred = [0.0_f64; MAX_BARRIER_POINTS];
        let mut v_pot_total = 0.0_f64;
        for i in 0..p {
            let v_b0 = bank.gather_port_velocity(&accesses[i]);
            if self.wire_mass_kg[i] > 0.0 {
                let m = self.wire_mass_kg[i];
                let w = self.wire_omega[i];
                let sig = if self.lossless_audit {
                    0.0
                } else {
                    self.wire_sigma[i]
                };
                let det = 1.0 + dt * sig + (h * w) * (h * w);
                v_w0[i] = (self.wire_vel[i] - h * w * w * self.wire_pos[i]) / det;
                y_w[i] = 1.0 / (m * det);
            }
            let d =
                (self.wire_pos[i] + h * v_w0[i]) - (w_bank_n[i] + h * v_b0) - self.clearance_m[i];
            delta_pred[i] = d;
            if d > 0.0 {
                v_pot_total += (self.stiffness_k[i] / (self.exponent_p[i] + 1.0))
                    * d.powf(self.exponent_p[i] + 1.0);
            }
        }
        let denom_e = (2.0 * (v_pot_total + self.shift_c0)).sqrt();
        let mut g = [0.0_f64; MAX_BARRIER_POINTS];
        let mut r_hc = [0.0_f64; MAX_BARRIER_POINTS];
        for i in 0..p {
            if delta_pred[i] > 0.0 {
                let dv = self.stiffness_k[i] * delta_pred[i].powf(self.exponent_p[i]);
                g[i] = dv / denom_e;
                if !self.lossless_audit {
                    r_hc[i] = self.damping_eta[i] * dv;
                }
            }
        }
        BedGradientEval {
            v_w0,
            y_w,
            delta_pred,
            g,
            r_hc,
        }
    }

    /// Stored wire oscillator + shared SAV collision potential energy (J).
    pub fn hamiltonian_energy_j(&self) -> f64 {
        let mut e = 0.5 * self.r_sav * self.r_sav;
        for i in 0..self.n_points {
            let m = self.wire_mass_kg[i];
            if m > 0.0 {
                let w = self.wire_omega[i];
                e += 0.5
                    * m
                    * (self.wire_vel[i] * self.wire_vel[i] + (w * self.wire_pos[i]).powi(2));
            }
        }
        e
    }
}

const DEFAULT_TIP_RADIUS_M: f64 = 0.0008;
const DEFAULT_STRING_RADIUS_M: f64 = 0.0004;
const DEFAULT_TIP_MASS_KG: f64 = 3.5e-4;
const DEFAULT_MU_STATIC: f64 = 0.32;
const DEFAULT_MU_KINETIC: f64 = 0.20;
const DEFAULT_STRIBECK_VEL_M_S: f64 = 0.05;
const DEFAULT_HERTZ_STIFFNESS: f64 = 2.5e7;
const DEFAULT_BEVEL_ANGLE_RAD: f64 = 0.65;
const DEFAULT_CONTACT_ETA_S_M: f64 = 0.20;
const AXIAL_STIFFNESS_RATIO: f64 = 4.0;
const STATIONARY_STALL_TIMEOUT_S: f64 = 0.010;
const CONTACT_SAV_SHIFT_C0: f64 = 1.0e-12;

/// Computes exact static modal compliance `sum_{omega_k > 0} phi_k^2 / omega_k^2` (`m / N`).
#[inline]
fn bank_static_compliance(bank: &ModalBank, access: &ModalAccess) -> f64 {
    let start = access.window.start.min(bank.padded_len);
    let end = access.window.end.min(bank.padded_len);
    let mut sum = 0.0_f64;
    for k in start..end {
        let w = bank.omega_prewarped[k];
        if w > 0.0 {
            let s = access.phi[k] / w;
            sum += s * s;
        }
    }
    sum
}

/// 2-DOF compliant cantilever plectrum/nail/fingertip pluck exciter with true 2D
/// `(vertical, horizontal)` rounded-nose capsule contact geometry, non-iterative
/// chain-rule Hertzian DEQ-SAV normal contact, and regularized dynamic Coulomb/Stribeck
/// tangential friction (Cuzzucoli & Lombardo CMJ 1999; Pavlidou ISMA 1997;
/// Chadefaux et al. JASA 2013; Ducceschi–Bilbao–Russo DEQ-SAV 2020–2026).
///
/// A single unified 2D contact loop governs engagement, stick/slip draw, continuous
/// normal/tangent polarization rotation around the curved tip nose of effective radius
/// `R_eff = slip_width_m + string_radius_m`, smooth `C^2` Hertzian separation, and
/// natural geometric detachment — with zero prescribed unloading envelopes `g(u)`,
/// zero threshold phase switches, and zero kinematic slide proxies.
#[derive(Clone, Debug)]
pub struct PluckExciter {
    /// Cantilever bending stiffness `k_bend` along pull axis `e_parallel` (`N / m`).
    pub stiffness_k: f64,
    /// Cantilever internal viscoelastic damping (`N * s / m`, zeroed in lossless audit).
    pub damping_c: f64,
    /// Target peak static pluck force (`N`), setting physical lateral engagement offset `d_perp_0`.
    pub slip_threshold_n: f64,
    /// Physical curved plectrum/nail/fingertip nose radius `R_tip` (`m`).
    pub slip_width_m: f64,
    /// Effective plectrum/nail/fingertip modal mass (`kg`).
    pub tip_mass_kg: f64,
    /// Physical string radius `r_s` (`m`).
    pub string_radius_m: f64,
    /// Static Coulomb friction coefficient `mu_s >= mu_k`.
    pub friction_mu_static: f64,
    /// Kinetic Coulomb friction coefficient `mu_k >= 0`.
    pub friction_mu_kinetic: f64,
    /// Stribeck velocity transition scale `v_s` (`m / s`).
    pub stribeck_vel_m_s: f64,
    /// Hertzian normal contact stiffness `K_H = (4/3) E* sqrt(R_eff)` (`N / m^(3/2)`).
    pub contact_stiffness_hertz: f64,
    /// Hunt–Crossley normal contact damping factor `eta` (`s / m`, zeroed in lossless audit).
    pub contact_eta_s_m: f64,
    /// Physical bevel/presentation rake angle relative to `e_perp` (`rad`).
    pub bevel_angle_rad: f64,
    /// Pluck angle relative to top-plate normal (`0` = apoyando/vertical, `pi/2` = tirando/horizontal).
    pub pluck_angle_rad: f64,
    /// Scalar base travel along the pluck axis (`m`; callers may assign `cos(a)*w_v0 + sin(a)*w_h0`).
    pub finger_pos_m: f64,
    /// Base hand/jack pull velocity along the pluck axis (`m / s`).
    pub finger_vel_m_s: f64,
    /// Whether the plectrum/tip is currently engaged against the string.
    pub engaged: bool,
    /// Lossless audit flag (zeros cantilever damping, Hunt–Crossley damping, and sliding friction).
    pub lossless_audit: bool,
    /// Step execution counter for Gate G9 verification.
    pub steps_executed: u64,
    geometry_synced: bool,
    ep_v: f64,
    ep_h: f64,
    eperp_v: f64,
    eperp_h: f64,
    b_v: f64,
    b_h: f64,
    base_v: f64,
    base_h: f64,
    tip_v: f64,
    tip_h: f64,
    tip_vv: f64,
    tip_vh: f64,
    r_sav: f64,
    stall_time_s: f64,
    last_step_dissipated_j: f64,
    last_step_base_work_j: f64,
}

impl PluckExciter {
    /// Creates an idle 2-DOF compliant cantilever rounded-nose pluck exciter with SI defaults.
    pub fn new(
        stiffness_k: f64,
        damping_c: f64,
        slip_threshold_n: f64,
        pluck_angle_rad: f64,
    ) -> Self {
        Self {
            stiffness_k: stiffness_k.max(1.0),
            damping_c: damping_c.max(0.0),
            slip_threshold_n: slip_threshold_n.max(1e-4),
            slip_width_m: DEFAULT_TIP_RADIUS_M,
            tip_mass_kg: DEFAULT_TIP_MASS_KG,
            string_radius_m: DEFAULT_STRING_RADIUS_M,
            friction_mu_static: DEFAULT_MU_STATIC,
            friction_mu_kinetic: DEFAULT_MU_KINETIC,
            stribeck_vel_m_s: DEFAULT_STRIBECK_VEL_M_S,
            contact_stiffness_hertz: DEFAULT_HERTZ_STIFFNESS,
            contact_eta_s_m: DEFAULT_CONTACT_ETA_S_M,
            bevel_angle_rad: DEFAULT_BEVEL_ANGLE_RAD,
            pluck_angle_rad,
            finger_pos_m: 0.0,
            finger_vel_m_s: 0.0,
            engaged: false,
            lossless_audit: false,
            steps_executed: 0,
            geometry_synced: true,
            ep_v: 1.0,
            ep_h: 0.0,
            eperp_v: 0.0,
            eperp_h: 1.0,
            b_v: 0.0,
            b_h: -1.0,
            base_v: 0.0,
            base_h: 0.0,
            tip_v: 0.0,
            tip_h: 0.0,
            tip_vv: 0.0,
            tip_vh: 0.0,
            r_sav: (2.0 * CONTACT_SAV_SHIFT_C0).sqrt(),
            stall_time_s: 0.0,
            last_step_dissipated_j: 0.0,
            last_step_base_work_j: 0.0,
        }
    }

    /// Builder setting the physical curved tip/nose radius `R_tip` (`m`).
    #[inline]
    pub fn with_slip_width_m(mut self, slip_width_m: f64) -> Self {
        self.slip_width_m = if slip_width_m.is_finite() {
            slip_width_m.clamp(5.0e-5, 0.010)
        } else {
            DEFAULT_TIP_RADIUS_M
        };
        self
    }

    /// Builder setting effective plectrum/nail/fingertip modal mass (`kg`).
    #[inline]
    pub fn with_tip_mass_kg(mut self, tip_mass_kg: f64) -> Self {
        self.tip_mass_kg = if tip_mass_kg.is_finite() {
            tip_mass_kg.clamp(1.0e-6, 0.020)
        } else {
            DEFAULT_TIP_MASS_KG
        };
        self
    }

    /// Builder setting physical string radius `r_s` (`m`).
    #[inline]
    pub fn with_string_radius_m(mut self, string_radius_m: f64) -> Self {
        self.string_radius_m = if string_radius_m.is_finite() {
            string_radius_m.clamp(5.0e-5, 0.005)
        } else {
            DEFAULT_STRING_RADIUS_M
        };
        self
    }

    /// Builder setting static and kinetic Coulomb friction coefficients `(mu_s, mu_k)`.
    #[inline]
    pub fn with_friction(mut self, mu_static: f64, mu_kinetic: f64) -> Self {
        let mk = if mu_kinetic.is_finite() {
            mu_kinetic.clamp(0.0, 2.0)
        } else {
            DEFAULT_MU_KINETIC
        };
        let ms = if mu_static.is_finite() {
            mu_static.clamp(mk, 2.5)
        } else {
            DEFAULT_MU_STATIC.max(mk)
        };
        self.friction_mu_static = ms;
        self.friction_mu_kinetic = mk;
        self
    }

    /// Builder setting Hertzian contact stiffness `K_H = (4/3) E* sqrt(R_eff)` (`N / m^(3/2)`).
    #[inline]
    pub fn with_contact_stiffness_hertz(mut self, k_hertz: f64) -> Self {
        self.contact_stiffness_hertz = if k_hertz.is_finite() {
            k_hertz.clamp(1.0e4, 1.0e10)
        } else {
            DEFAULT_HERTZ_STIFFNESS
        };
        self
    }

    /// Builder setting physical bevel/presentation rake angle relative to `e_perp` (`rad`).
    #[inline]
    pub fn with_bevel_angle_rad(mut self, bevel_angle_rad: f64) -> Self {
        self.bevel_angle_rad = if bevel_angle_rad.is_finite() {
            bevel_angle_rad.clamp(0.25, 1.25)
        } else {
            DEFAULT_BEVEL_ANGLE_RAD
        };
        self
    }

    /// Builder setting Stribeck velocity transition scale `v_s` (`m / s`).
    #[inline]
    pub fn with_stribeck_vel_m_s(mut self, stribeck_vel_m_s: f64) -> Self {
        self.stribeck_vel_m_s = if stribeck_vel_m_s.is_finite() {
            stribeck_vel_m_s.clamp(1.0e-4, 5.0)
        } else {
            DEFAULT_STRIBECK_VEL_M_S
        };
        self
    }

    /// Builder setting Hunt–Crossley normal contact damping factor `eta` (`s / m`).
    #[inline]
    pub fn with_contact_eta_s_m(mut self, contact_eta_s_m: f64) -> Self {
        self.contact_eta_s_m = if contact_eta_s_m.is_finite() {
            contact_eta_s_m.clamp(0.0, 20.0)
        } else {
            DEFAULT_CONTACT_ETA_S_M
        };
        self
    }

    /// Initiates a pluck draw at velocity `pull_vel_m_s` and angle `pluck_angle_rad`.
    ///
    /// Exact 2D engagement offset `d_perp_0` and relaxed tip position are computed lazily on
    /// the first [`Self::step_dual_pol`] call from actual string static compliance, Hertzian
    /// stiffness, cantilever stiffness, and live string displacement `(w_v0, w_h0)`.
    pub fn trigger(&mut self, pull_vel_m_s: f64, pluck_angle_rad: f64, slip_threshold_n: f64) {
        self.finger_pos_m = 0.0;
        self.finger_vel_m_s = pull_vel_m_s;
        self.pluck_angle_rad = pluck_angle_rad;
        self.slip_threshold_n = slip_threshold_n.max(1e-4);
        self.engaged = true;
        self.geometry_synced = false;
        self.base_v = 0.0;
        self.base_h = 0.0;
        self.tip_v = 0.0;
        self.tip_h = 0.0;
        self.tip_vv = 0.0;
        self.tip_vh = 0.0;
        self.r_sav = (2.0 * CONTACT_SAV_SHIFT_C0).sqrt();
        self.stall_time_s = 0.0;
    }

    /// Resets 2-DOF cantilever and DEQ-SAV contact state without allocation.
    pub fn reset(&mut self) {
        self.finger_pos_m = 0.0;
        self.finger_vel_m_s = 0.0;
        self.engaged = false;
        self.last_step_dissipated_j = 0.0;
        self.last_step_base_work_j = 0.0;
        self.clear_active_state();
    }

    /// Returns `(dissipated_j, base_work_j)` recorded on the most recent [`Self::step_dual_pol`]
    /// call (cantilever viscoelastic + Hertzian Hunt–Crossley + tangential friction dissipation,
    /// and base-hand pull work; excludes string modal bank dissipation).
    #[inline]
    pub fn last_step_energy_terms(&self) -> (f64, f64) {
        (self.last_step_dissipated_j, self.last_step_base_work_j)
    }

    #[inline]
    fn clamped_tip_radius_m(&self) -> f64 {
        if self.slip_width_m.is_finite() {
            self.slip_width_m.clamp(5.0e-5, 0.010)
        } else {
            DEFAULT_TIP_RADIUS_M
        }
    }

    #[inline]
    fn effective_radius_m(&self) -> f64 {
        let r_str = if self.string_radius_m.is_finite() {
            self.string_radius_m.clamp(5.0e-5, 0.005)
        } else {
            DEFAULT_STRING_RADIUS_M
        };
        self.clamped_tip_radius_m() + r_str
    }

    #[inline]
    fn clamped_tip_mass_kg(&self) -> f64 {
        if self.tip_mass_kg.is_finite() {
            self.tip_mass_kg.clamp(1.0e-6, 0.020)
        } else {
            DEFAULT_TIP_MASS_KG
        }
    }

    #[inline]
    fn clamped_hertz_k(&self) -> f64 {
        if self.contact_stiffness_hertz.is_finite() {
            self.contact_stiffness_hertz.clamp(1.0e4, 1.0e10)
        } else {
            DEFAULT_HERTZ_STIFFNESS
        }
    }

    #[inline]
    fn clear_active_state(&mut self) {
        self.geometry_synced = true;
        self.base_v = 0.0;
        self.base_h = 0.0;
        self.tip_v = 0.0;
        self.tip_h = 0.0;
        self.tip_vv = 0.0;
        self.tip_vh = 0.0;
        self.r_sav = (2.0 * CONTACT_SAV_SHIFT_C0).sqrt();
        self.stall_time_s = 0.0;
    }

    fn init_contact_geometry(
        &mut self,
        vert_bank: &ModalBank,
        vert_access: &ModalAccess,
        horiz_bank: &ModalBank,
        horiz_access: &ModalAccess,
    ) {
        let psi = if self.bevel_angle_rad.is_finite() {
            self.bevel_angle_rad.clamp(0.25, 1.25)
        } else {
            DEFAULT_BEVEL_ANGLE_RAD
        };
        let (sp, cp) = psi.sin_cos();
        let mu_k = if self.lossless_audit {
            0.0
        } else if self.friction_mu_kinetic.is_finite() {
            self.friction_mu_kinetic.clamp(0.0, 2.0)
        } else {
            DEFAULT_MU_KINETIC
        };
        // Align the resultant bevel+friction draw force vector directly along `pluck_angle_rad`
        // (while the curved nose subsequently rotates the force angle continuously in 2D).
        let side = if self.pluck_angle_rad < 0.0 { -1.0 } else { 1.0 };
        let delta_bevel = (sp - mu_k * cp).max(0.0).atan2((cp + mu_k * sp).max(1.0e-6));
        let pull_angle = self.pluck_angle_rad - side * delta_bevel;
        let (sin_a, cos_a) = pull_angle.sin_cos();
        let dir_par = if self.finger_vel_m_s < 0.0 { -1.0 } else { 1.0 };
        let ep_v = dir_par * cos_a;
        let ep_h = dir_par * sin_a;
        // Mirror transverse side for negative pluck angles so `+alpha` (tan/tuo) and `-alpha`
        // (tiao/pi) induce exact opposite horizontal polarizations while keeping vertical > 0.
        let eperp_v = -side * ep_h;
        let eperp_h = side * ep_v;

        self.ep_v = ep_v;
        self.ep_h = ep_h;
        self.eperp_v = eperp_v;
        self.eperp_h = eperp_h;
        self.b_v = sp * ep_v - cp * eperp_v;
        self.b_h = sp * ep_h - cp * eperp_h;

        let k_bend = self.stiffness_k.max(1.0);
        let k_axial = AXIAL_STIFFNESS_RATIO * k_bend;
        let c_v = bank_static_compliance(vert_bank, vert_access);
        let c_h = bank_static_compliance(horiz_bank, horiz_access);
        let c_perp_tot = eperp_v * eperp_v * c_v + eperp_h * eperp_h * c_h + 1.0 / k_axial;

        let r_eff = self.effective_radius_m();
        let k_hertz = self.clamped_hertz_k();
        let inv_k_hertz_23 = k_hertz.powf(-2.0 / 3.0);
        let target_f_par = self.slip_threshold_n.max(1.0e-4);

        // Exact continuous static peak parallel draw force over the bevel + circular nose profile
        // `theta in [psi, pi/2)` including transverse compliance `c_perp_tot` and Hertzian `delta_h`.
        let theta_max = core::f64::consts::FRAC_PI_2 - 1.0e-4;
        let max_f_par = |d_perp: f64| -> f64 {
            const N_THETA: usize = 32;
            let mut best = 0.0_f64;
            for i in 0..=N_THETA {
                let theta = psi + (theta_max - psi) * (i as f64 / N_THETA as f64);
                let (st, ct) = theta.sin_cos();
                let rhs = d_perp + r_eff * st;
                if rhs <= 0.0 {
                    continue;
                }
                let a = c_perp_tot * (st - mu_k * ct).max(0.0);
                let b = st * inv_k_hertz_23;
                let x = if a <= 1.0e-30 {
                    (rhs / b).sqrt()
                } else {
                    // Convex strictly increasing cubic `a * x^3 + b * x^2 - rhs = 0` for `x = f_n^(1/3) > 0`.
                    let mut x = (rhs / a).cbrt().min((rhs / b).sqrt());
                    for _ in 0..6 {
                        let x2 = x * x;
                        let f = a * x2 * x + b * x2 - rhs;
                        let df = (3.0 * a * x + 2.0 * b) * x;
                        if df <= 0.0 {
                            break;
                        }
                        let dx = f / df;
                        x = (x - dx).max(0.0);
                        if dx.abs() <= 1.0e-12 * x.max(1.0e-12) {
                            break;
                        }
                    }
                    x
                };
                let f_n = x * x * x;
                let f_par = f_n * (ct + mu_k * st);
                if f_par > best {
                    best = f_par;
                }
            }
            best
        };

        let mut d_lo = -r_eff;
        let mut d_hi = r_eff.max(c_perp_tot * target_f_par * 2.0 + 1.0e-4);
        while max_f_par(d_hi) < target_f_par && d_hi < 1.0 {
            d_hi = d_hi * 2.0 + r_eff;
        }
        for _ in 0..24 {
            let d_mid = 0.5 * (d_lo + d_hi);
            if max_f_par(d_mid) < target_f_par {
                d_lo = d_mid;
            } else {
                d_hi = d_mid;
            }
        }
        let d_perp_0 = 0.5 * (d_lo + d_hi);
        // Strictly C^1-continuous initial placement across bevel (`>= -R_eff*sin(psi)`) and nose.
        let d_par_0 = if d_perp_0 >= -r_eff * sp {
            -(r_eff + d_perp_0 * sp) / cp
        } else {
            -(r_eff * r_eff - d_perp_0 * d_perp_0).max(0.0).sqrt()
        };

        let w_v0 = vert_bank.current_port_displacement(vert_access);
        let w_h0 = horiz_bank.current_port_displacement(horiz_access);
        self.base_v = w_v0 + d_par_0 * ep_v + d_perp_0 * eperp_v;
        self.base_h = w_h0 + d_par_0 * ep_h + d_perp_0 * eperp_h;
        self.tip_v = self.base_v;
        self.tip_h = self.base_h;
        self.tip_vv = 0.0;
        self.tip_vh = 0.0;
        self.r_sav = (2.0 * CONTACT_SAV_SHIFT_C0).sqrt();
        self.stall_time_s = 0.0;
        self.geometry_synced = true;
    }

    /// Advances one unified implicit-midpoint 2-DOF cantilever + 2D rounded-nose Hertzian
    /// DEQ-SAV + regularized Stribeck/Coulomb friction step against vertical and horizontal
    /// string polarizations.
    pub fn step_dual_pol(
        &mut self,
        vert_bank: &mut ModalBank,
        vert_access: &ModalAccess,
        horiz_bank: &mut ModalBank,
        horiz_access: &ModalAccess,
        dt: f64,
    ) -> (f64, f64) {
        self.steps_executed += 1;
        self.last_step_dissipated_j = 0.0;
        self.last_step_base_work_j = 0.0;
        if !self.engaged {
            self.clear_active_state();
            vert_bank.step_exact_simd(None);
            horiz_bank.step_exact_simd(None);
            return (0.0, 0.0);
        }

        if !self.geometry_synced {
            self.init_contact_geometry(vert_bank, vert_access, horiz_bank, horiz_access);
        }

        if self.finger_vel_m_s.abs() <= 1.0e-9 {
            self.stall_time_s += dt;
            if self.stall_time_s >= STATIONARY_STALL_TIMEOUT_S {
                self.engaged = false;
                self.clear_active_state();
                vert_bank.step_exact_simd(None);
                horiz_bank.step_exact_simd(None);
                return (0.0, 0.0);
            }
        } else {
            self.stall_time_s = 0.0;
        }

        let h = 0.5 * dt;
        let k_bend = self.stiffness_k.max(1.0);
        let k_axial = AXIAL_STIFFNESS_RATIO * k_bend;
        let m_tip = self.clamped_tip_mass_kg();
        let c_eff = if self.lossless_audit {
            0.0
        } else {
            self.damping_c.max(0.0)
        };
        let r_eff = self.effective_radius_m();
        let k_hertz = self.clamped_hertz_k();

        let (ep_v, ep_h) = (self.ep_v, self.ep_h);
        let (eperp_v, eperp_h) = (self.eperp_v, self.eperp_h);
        let v_pull_mag = self.finger_vel_m_s.abs();
        let vb_v = v_pull_mag * ep_v;
        let vb_h = v_pull_mag * ep_h;

        let base_mid_v = self.base_v + h * vb_v;
        let base_mid_h = self.base_h + h * vb_h;
        let base_next_v = self.base_v + dt * vb_v;
        let base_next_h = self.base_h + dt * vb_h;
        self.finger_pos_m += dt * self.finger_vel_m_s;

        // Anisotropic 2-DOF cantilever free midpoint prediction in `(e_parallel, e_perp)`.
        let xt_par = self.tip_v * ep_v + self.tip_h * ep_h;
        let xt_perp = self.tip_v * eperp_v + self.tip_h * eperp_h;
        let vt_par = self.tip_vv * ep_v + self.tip_vh * ep_h;
        let vt_perp = self.tip_vv * eperp_v + self.tip_vh * eperp_h;
        let xbm_par = base_mid_v * ep_v + base_mid_h * ep_h;
        let xbm_perp = base_mid_v * eperp_v + base_mid_h * eperp_h;

        let det_par = m_tip + h * c_eff + h * h * k_bend;
        let det_perp = m_tip + h * c_eff + h * h * k_axial;
        let vtf_par = (m_tip * vt_par + h * k_bend * (xbm_par - xt_par) + h * c_eff * v_pull_mag)
            / det_par;
        let vtf_perp = (m_tip * vt_perp + h * k_axial * (xbm_perp - xt_perp)) / det_perp;
        let xtf_par = xt_par + h * vtf_par;
        let xtf_perp = xt_perp + h * vtf_perp;
        let yt_par = h / det_par;
        let yt_perp = h / det_perp;

        let xt_free_v = xtf_par * ep_v + xtf_perp * eperp_v;
        let xt_free_h = xtf_par * ep_h + xtf_perp * eperp_h;
        let vt_free_v = vtf_par * ep_v + vtf_perp * eperp_v;
        let vt_free_h = vtf_par * ep_h + vtf_perp * eperp_h;

        vert_bank.predict_midpoint_simd(dt);
        horiz_bank.predict_midpoint_simd(dt);
        let w_v_free = vert_bank.gather_port_displacement(vert_access);
        let w_h_free = horiz_bank.gather_port_displacement(horiz_access);
        let v_v_free = vert_bank.gather_port_velocity(vert_access);
        let v_h_free = horiz_bank.gather_port_velocity(horiz_access);
        let y_str_v = h * vert_bank.port_mobility(vert_access, vert_access);
        let y_str_h = h * horiz_bank.port_mobility(horiz_access, horiz_access);

        // Exact 2D rounded-nose capsule SDF: ray `x_tip + s * b_hat`, `s >= 0`, radius `R_eff`.
        let p_v = w_v_free - xt_free_v;
        let p_h = w_h_free - xt_free_h;
        let s_proj = (p_v * self.b_v + p_h * self.b_h).max(0.0);
        let e_v = p_v - s_proj * self.b_v;
        let e_h = p_h - s_proj * self.b_h;
        let dist = e_v.hypot(e_h);
        let delta_n = r_eff - dist;
        let d_dot_ep = -(p_v * ep_v + p_h * ep_h);

        let advance_free_tip = |exc: &mut Self| {
            exc.tip_vv = 2.0 * vt_free_v - exc.tip_vv;
            exc.tip_vh = 2.0 * vt_free_h - exc.tip_vh;
            exc.tip_v = 2.0 * xt_free_v - exc.tip_v;
            exc.tip_h = 2.0 * xt_free_h - exc.tip_h;
            exc.base_v = base_next_v;
            exc.base_h = base_next_h;
        };

        if delta_n <= 0.0 || dist <= 1.0e-12 {
            let mut contact_reset_diss = 0.0_f64;
            if !self.lossless_audit {
                contact_reset_diss = (0.5 * self.r_sav * self.r_sav - CONTACT_SAV_SHIFT_C0).max(0.0);
                self.r_sav = (2.0 * CONTACT_SAV_SHIFT_C0).sqrt();
            }
            if delta_n <= 0.0 && d_dot_ep > 0.0 {
                self.last_step_dissipated_j = contact_reset_diss;
                self.engaged = false;
                self.clear_active_state();
                vert_bank.reflect_state_simd();
                horiz_bank.reflect_state_simd();
                return (0.0, 0.0);
            }
            self.last_step_dissipated_j = contact_reset_diss
                + dt
                    * c_eff
                    * ((v_pull_mag - vtf_par) * (v_pull_mag - vtf_par) + vtf_perp * vtf_perp);
            self.last_step_base_work_j = dt
                * (k_bend * (xbm_par - xtf_par) + c_eff * (v_pull_mag - vtf_par))
                * v_pull_mag;
            advance_free_tip(self);
            vert_bank.reflect_state_simd();
            horiz_bank.reflect_state_simd();
            return (0.0, 0.0);
        }

        // Exact continuously rotating unit normal (tip -> string) and tangent on curved tip.
        let n_v = e_v / dist;
        let n_h = e_h / dist;
        let t_v = -n_h;
        let t_h = n_v;

        let n_par = n_v * ep_v + n_h * ep_h;
        let n_perp = n_v * eperp_v + n_h * eperp_h;
        let t_par = t_v * ep_v + t_h * ep_h;
        let t_perp = t_v * eperp_v + t_h * eperp_h;
        let y_nn = n_v * n_v * y_str_v
            + n_h * n_h * y_str_h
            + n_par * n_par * yt_par
            + n_perp * n_perp * yt_perp;
        let y_nt = t_v * n_v * y_str_v
            + t_h * n_h * y_str_h
            + t_par * n_par * yt_par
            + t_perp * n_perp * yt_perp;
        let y_tt = t_v * t_v * y_str_v
            + t_h * t_h * y_str_h
            + t_par * t_par * yt_par
            + t_perp * t_perp * yt_perp;

        // Exact coupled 2x2 `(n, t)` DEQ-SAV Hertzian normal + passive Stribeck/Coulomb tangential solve.
        let v_n0 = (vt_free_v - v_v_free) * n_v + (vt_free_h - v_h_free) * n_h;
        let v_t0 = (vt_free_v - v_v_free) * t_v + (vt_free_h - v_h_free) * t_h;
        let dv = k_hertz * delta_n * delta_n.sqrt();
        let v_pot = 0.4 * dv * delta_n;
        let g_star = dv / (2.0 * (v_pot + CONTACT_SAV_SHIFT_C0)).sqrt();
        let eta_eff = if self.lossless_audit {
            0.0
        } else if self.contact_eta_s_m.is_finite() {
            self.contact_eta_s_m.max(0.0)
        } else {
            0.0
        };
        let r_hc = eta_eff * dv;
        let f_n0 = g_star * self.r_sav;
        let a_n = h * g_star * g_star + r_hc;

        let solve_2x2 = |r_fric: f64| -> (f64, f64) {
            let m00 = 1.0 + a_n * y_nn;
            let m01 = a_n * y_nt;
            let m10 = r_fric * y_nt;
            let m11 = 1.0 + r_fric * y_tt;
            let rhs0 = f_n0 + a_n * v_n0;
            let rhs1 = r_fric * v_t0;
            let inv_det = 1.0 / (m00 * m11 - m01 * m10).max(1.0);
            (
                (m11 * rhs0 - m01 * rhs1) * inv_det,
                (m00 * rhs1 - m10 * rhs0) * inv_det,
            )
        };

        let mut r_fric = 0.0_f64;
        let (mut f_n, mut f_t) = solve_2x2(r_fric);
        if !self.lossless_audit {
            let mu_k = if self.friction_mu_kinetic.is_finite() {
                self.friction_mu_kinetic.clamp(0.0, 2.0)
            } else {
                DEFAULT_MU_KINETIC
            };
            let mu_s = if self.friction_mu_static.is_finite() {
                self.friction_mu_static.clamp(mu_k, 2.5)
            } else {
                DEFAULT_MU_STATIC.max(mu_k)
            };
            let v_s = if self.stribeck_vel_m_s.is_finite() {
                self.stribeck_vel_m_s.max(1.0e-4)
            } else {
                DEFAULT_STRIBECK_VEL_M_S
            };
            // Fixed-point iterations on passive `r_fric >= 0` so `f_t = r_fric * v_t_mid` holds exactly.
            for _ in 0..3 {
                let v_t_est = v_t0 - y_nt * f_n - y_tt * f_t;
                let ratio_v = v_t_est / v_s;
                let mu_v = mu_k + (mu_s - mu_k) * (-ratio_v * ratio_v).exp();
                let f_t_lim = mu_v * f_n.max(0.0);
                r_fric = f_t_lim / v_t_est.hypot(1.0e-3);
                (f_n, f_t) = solve_2x2(r_fric);
            }
        }

        let v_n_mid = v_n0 - y_nn * f_n - y_nt * f_t;
        let v_t_mid = v_t0 - y_nt * f_n - y_tt * f_t;
        let r_mid = self.r_sav + h * g_star * v_n_mid;

        let guard_fail = r_mid <= 0.0
            || f_n <= 0.0
            || (!self.lossless_audit
                && !van_walstijn_contact_guard(
                    delta_n,
                    self.r_sav,
                    r_mid,
                    CONTACT_SAV_SHIFT_C0,
                ));
        let mut contact_diss = 0.0_f64;
        if guard_fail {
            f_n = 0.0;
            f_t = 0.0;
            if !self.lossless_audit {
                contact_diss = (0.5 * self.r_sav * self.r_sav - CONTACT_SAV_SHIFT_C0).max(0.0);
                self.r_sav = (2.0 * CONTACT_SAV_SHIFT_C0).sqrt();
            }
            if d_dot_ep > 0.0 {
                self.last_step_dissipated_j = contact_diss;
                self.engaged = false;
                self.clear_active_state();
                vert_bank.reflect_state_simd();
                horiz_bank.reflect_state_simd();
                return (0.0, 0.0);
            }
        } else {
            self.r_sav += dt * g_star * v_n_mid;
            if !self.lossless_audit {
                contact_diss = dt * (r_hc * v_n_mid * v_n_mid + r_fric * v_t_mid * v_t_mid);
            }
        }

        // Newton's 3rd law: `+F` on strings, `-F` on 2-DOF cantilever tip.
        let fv = f_n * n_v + f_t * t_v;
        let fh = f_n * n_h + f_t * t_h;
        let f_par = fv * ep_v + fh * ep_h;
        let f_perp = fv * eperp_v + fh * eperp_h;
        let vtm_par = vtf_par - yt_par * f_par;
        let vtm_perp = vtf_perp - yt_perp * f_perp;
        let xtm_par = xt_par + h * vtm_par;
        let xtm_perp = xt_perp + h * vtm_perp;
        let vtm_v = vtm_par * ep_v + vtm_perp * eperp_v;
        let vtm_h = vtm_par * ep_h + vtm_perp * eperp_h;
        let xtm_v = xtm_par * ep_v + xtm_perp * eperp_v;
        let xtm_h = xtm_par * ep_h + xtm_perp * eperp_h;

        self.last_step_dissipated_j = contact_diss
            + dt
                * c_eff
                * ((v_pull_mag - vtm_par) * (v_pull_mag - vtm_par) + vtm_perp * vtm_perp);
        self.last_step_base_work_j = dt
            * (k_bend * (xbm_par - xtm_par) + c_eff * (v_pull_mag - vtm_par))
            * v_pull_mag;

        self.tip_vv = 2.0 * vtm_v - self.tip_vv;
        self.tip_vh = 2.0 * vtm_h - self.tip_vh;
        self.tip_v = 2.0 * xtm_v - self.tip_v;
        self.tip_h = 2.0 * xtm_h - self.tip_h;
        self.base_v = base_next_v;
        self.base_h = base_next_h;

        vert_bank.scatter_and_reflect_simd(vert_access, fv, dt);
        horiz_bank.scatter_and_reflect_simd(horiz_access, fh, dt);
        (fv, fh)
    }

    /// Stored 2-DOF cantilever kinetic + anisotropic bending/axial potential + DEQ-SAV
    /// Hertzian contact potential energy (`J`; strictly `0.0` once detached).
    #[inline]
    pub fn hamiltonian_energy_j(&self) -> f64 {
        if !self.engaged {
            return 0.0;
        }
        let m_tip = self.clamped_tip_mass_kg();
        let k_bend = self.stiffness_k.max(1.0);
        let k_axial = AXIAL_STIFFNESS_RATIO * k_bend;
        let dv = self.base_v - self.tip_v;
        let dh = self.base_h - self.tip_h;
        let q_par = dv * self.ep_v + dh * self.ep_h;
        let q_perp = dv * self.eperp_v + dh * self.eperp_h;
        let ke = 0.5 * m_tip * (self.tip_vv * self.tip_vv + self.tip_vh * self.tip_vh);
        let pe = 0.5 * (k_bend * q_par * q_par + k_axial * q_perp * q_perp);
        let e_contact = (0.5 * self.r_sav * self.r_sav - CONTACT_SAV_SHIFT_C0).max(0.0);
        ke + pe + e_contact
    }
}
