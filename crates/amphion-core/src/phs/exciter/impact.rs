//! Closed-form MD-SAV Hunt-Crossley mallet, multi-point unilateral barrier bed,
//! and viscoelastic fingertip/plectrum pluck exciter.
//!
//! The 2-DOF piano hammer lives in [`crate::phs::exciter::piano_hammer`] and is re-exported here.

use crate::phs::exciter::van_walstijn_contact_guard;
use crate::phs::{DiracJunction, ModalAccess, ModalBank, SchurPortWorkspace};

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

const DEFAULT_SLIP_WIDTH_M: f64 = 0.0008;
const CANTILEVER_RES_HZ: f64 = 2_400.0;
const MIN_TIP_MASS_KG: f64 = 2.0e-5;
const MAX_TIP_MASS_KG: f64 = 2.0e-3;
const CONTACT_SAV_SHIFT_C0: f64 = 1.0e-12;
const MIN_BEVEL_SLOPE: f64 = 1.25;

/// Computes the physical effective tip mass (`kg`) of a flexural plectrum/nail cantilever.
#[inline]
fn cantilever_tip_mass_kg(stiffness_k: f64) -> f64 {
    let omega_tip = std::f64::consts::TAU * CANTILEVER_RES_HZ;
    (stiffness_k.max(1.0) / (omega_tip * omega_tip)).clamp(MIN_TIP_MASS_KG, MAX_TIP_MASS_KG)
}

/// Contact phase of [`PluckExciter`] across compliant cantilever draw and curved-bevel sliding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum PluckPhase {
    #[default]
    Idle,
    StickDraw,
    BevelSlide,
}

/// 1-DOF compliant cantilever plectrum/nail/fingertip pluck exciter with a 2D smooth
/// $C^\infty$ hyperbolic rounded-wedge bevel and unilateral Hertzian DEQ-SAV contact.
///
/// No prescribed unloading envelope `g(u)` is used: once the coupled stick-draw load
/// reaches `slip_threshold_n`, the string slides physically along the convex bevel
/// `y_bevel(s) = H_b * (sqrt(1 + (s / a_eff)^2) - 1)` while the normal rotates smoothly
/// by `cos(theta(s)) = 1 / sqrt(1 + (y'_bevel(s))^2)`, unloading strictly by geometric
/// contact separation under Newton's 3rd law (`+F` on string, `-F` on cantilever tip).
#[derive(Clone, Debug)]
pub struct PluckExciter {
    /// Cantilever bending stiffness (`N / m`).
    pub stiffness_k: f64,
    /// Cantilever internal viscoelastic damping (`N * s / m`).
    pub damping_c: f64,
    /// Static friction slip-onset threshold force (`N`).
    pub slip_threshold_n: f64,
    /// Physical curved bevel/nail/flesh edge half-width / radius (`m`).
    pub slip_width_m: f64,
    /// Pluck angle relative to top-plate normal (`0` = apoyando/vertical, `pi/2` = tirando/horizontal).
    pub pluck_angle_rad: f64,
    /// Cantilever base hand/jack displacement along the pluck axis (`m`).
    pub finger_pos_m: f64,
    /// Cantilever base hand/jack pull velocity (`m / s`).
    pub finger_vel_m_s: f64,
    /// Whether the plectrum/tip is currently engaged against the string.
    pub engaged: bool,
    /// Lossless audit flag (zeros cantilever and Hunt-Crossley contact damping).
    pub lossless_audit: bool,
    /// Step execution counter for Gate G9 verification.
    pub steps_executed: u64,
    phase: PluckPhase,
    tip_disp_m: f64,
    tip_vel_m_s: f64,
    tip_mass_kg: f64,
    tip_synced: bool,
    slip_dir: f64,
    slip_s_m: f64,
    contact_delta0_m: f64,
    bevel_eff_width_m: f64,
    bevel_height_m: f64,
    contact_kc: f64,
    contact_eta: f64,
    r_sav: f64,
}

impl PluckExciter {
    /// Creates an idle 1-DOF compliant cantilever bevel pluck exciter.
    pub fn new(
        stiffness_k: f64,
        damping_c: f64,
        slip_threshold_n: f64,
        pluck_angle_rad: f64,
    ) -> Self {
        let k_tip = stiffness_k.max(1.0);
        Self {
            stiffness_k: k_tip,
            damping_c: damping_c.max(0.0),
            slip_threshold_n: slip_threshold_n.max(1e-4),
            slip_width_m: DEFAULT_SLIP_WIDTH_M,
            pluck_angle_rad,
            finger_pos_m: 0.0,
            finger_vel_m_s: 0.0,
            engaged: false,
            lossless_audit: false,
            steps_executed: 0,
            phase: PluckPhase::Idle,
            tip_disp_m: 0.0,
            tip_vel_m_s: 0.0,
            tip_mass_kg: cantilever_tip_mass_kg(k_tip),
            tip_synced: true,
            slip_dir: 1.0,
            slip_s_m: 0.0,
            contact_delta0_m: 0.0,
            bevel_eff_width_m: DEFAULT_SLIP_WIDTH_M,
            bevel_height_m: DEFAULT_SLIP_WIDTH_M,
            contact_kc: 0.0,
            contact_eta: 0.0,
            r_sav: (2.0 * CONTACT_SAV_SHIFT_C0).sqrt(),
        }
    }

    /// Builder setting the physical curved bevel/nail/flesh edge width (`m`).
    #[inline]
    pub fn with_slip_width_m(mut self, slip_width_m: f64) -> Self {
        self.slip_width_m = if slip_width_m.is_finite() {
            slip_width_m.clamp(5.0e-5, 0.010)
        } else {
            DEFAULT_SLIP_WIDTH_M
        };
        self
    }

    /// Initiates a pluck draw at velocity `pull_vel_m_s` and angle `pluck_angle_rad`.
    pub fn trigger(&mut self, pull_vel_m_s: f64, pluck_angle_rad: f64, slip_threshold_n: f64) {
        self.finger_pos_m = 0.0;
        self.finger_vel_m_s = pull_vel_m_s;
        self.pluck_angle_rad = pluck_angle_rad;
        self.slip_threshold_n = slip_threshold_n.max(1e-4);
        self.engaged = true;
        self.phase = PluckPhase::StickDraw;
        self.tip_disp_m = 0.0;
        self.tip_vel_m_s = 0.0;
        self.tip_mass_kg = cantilever_tip_mass_kg(self.stiffness_k);
        // Sync tip to `finger_pos_m` on the first step so callers overriding
        // `finger_pos_m = w_0` right after `trigger()` start relaxed at the string.
        self.tip_synced = false;
        self.slip_dir = if pull_vel_m_s < 0.0 { -1.0 } else { 1.0 };
        self.slip_s_m = 0.0;
        self.contact_delta0_m = 0.0;
        self.bevel_eff_width_m = self.clamped_slip_width_m();
        self.bevel_height_m = self.bevel_eff_width_m;
        self.contact_kc = 0.0;
        self.contact_eta = 0.0;
        self.r_sav = (2.0 * CONTACT_SAV_SHIFT_C0).sqrt();
    }

    /// Resets cantilever and contact state without allocation.
    pub fn reset(&mut self) {
        self.finger_pos_m = 0.0;
        self.finger_vel_m_s = 0.0;
        self.engaged = false;
        self.clear_active_state();
    }

    #[inline]
    fn clamped_slip_width_m(&self) -> f64 {
        if self.slip_width_m.is_finite() {
            self.slip_width_m.clamp(5.0e-5, 0.010)
        } else {
            DEFAULT_SLIP_WIDTH_M
        }
    }

    #[inline]
    fn clear_active_state(&mut self) {
        self.phase = PluckPhase::Idle;
        self.tip_disp_m = 0.0;
        self.tip_vel_m_s = 0.0;
        self.tip_synced = true;
        self.slip_s_m = 0.0;
        self.contact_delta0_m = 0.0;
        self.contact_kc = 0.0;
        self.contact_eta = 0.0;
        self.r_sav = (2.0 * CONTACT_SAV_SHIFT_C0).sqrt();
    }

    /// Advances one coupled implicit-midpoint cantilever + 2D curved-bevel unilateral DEQ-SAV
    /// step against vertical and horizontal string polarizations.
    pub fn step_dual_pol(
        &mut self,
        vert_bank: &mut ModalBank,
        vert_access: &ModalAccess,
        horiz_bank: &mut ModalBank,
        horiz_access: &ModalAccess,
        dt: f64,
    ) -> (f64, f64) {
        self.steps_executed += 1;
        if !self.engaged || self.phase == PluckPhase::Idle {
            self.engaged = false;
            self.clear_active_state();
            vert_bank.step_exact_simd(None);
            horiz_bank.step_exact_simd(None);
            return (0.0, 0.0);
        }

        if !self.tip_synced {
            self.tip_disp_m = self.finger_pos_m;
            self.tip_vel_m_s = 0.0;
            self.tip_mass_kg = cantilever_tip_mass_kg(self.stiffness_k);
            self.tip_synced = true;
        }

        let (sin_a, cos_a) = self.pluck_angle_rad.sin_cos();
        vert_bank.predict_midpoint_simd(dt);
        horiz_bank.predict_midpoint_simd(dt);
        let v_v_free = vert_bank.gather_port_velocity(vert_access);
        let v_h_free = horiz_bank.gather_port_velocity(horiz_access);
        let w_v_free = vert_bank.gather_port_displacement(vert_access);
        let w_h_free = horiz_bank.gather_port_displacement(horiz_access);
        let y_eff = cos_a * cos_a * vert_bank.port_mobility(vert_access, vert_access)
            + sin_a * sin_a * horiz_bank.port_mobility(horiz_access, horiz_access);

        let w_free_w = cos_a * w_v_free + sin_a * w_h_free;
        let v_free_w = cos_a * v_v_free + sin_a * v_h_free;
        let k_tip = self.stiffness_k.max(1.0);
        let c_eff = if self.lossless_audit {
            0.0
        } else {
            self.damping_c
        };
        let m_tip = self.tip_mass_kg;
        let h = 0.5 * dt;

        // Advance cantilever base coordinate `x_b` continuously along the pluck axis.
        let xb_next = self.finger_pos_m + self.finger_vel_m_s * dt;
        let xb_mid = 0.5 * (self.finger_pos_m + xb_next);
        self.finger_pos_m = xb_next;

        // Unconstrained implicit-midpoint cantilever tip prediction.
        let det_t = m_tip + h * c_eff + h * h * k_tip;
        let vt_free_w = (m_tip * self.tip_vel_m_s
            + h * k_tip * (xb_mid - self.tip_disp_m)
            + h * c_eff * self.finger_vel_m_s)
            / det_t;
        let xt_free_w = self.tip_disp_m + h * vt_free_w;
        let y_tip = h / det_t;

        let f_axis = match self.phase {
            PluckPhase::StickDraw => {
                // Exact 2x2 coupled implicit-midpoint stick constraint (`x_tip_mid == w_mid`).
                let denom = (h * y_tip + h * h * y_eff).max(1.0e-30);
                let f_unc_w = (xt_free_w - w_free_w) / denom;
                let f_applied = if f_unc_w.abs() >= self.slip_threshold_n {
                    let sigma = if f_unc_w >= 0.0 { 1.0 } else { -1.0 };
                    let f_peak = self.slip_threshold_n.copysign(f_unc_w);
                    let vt_mid_w = vt_free_w - y_tip * f_peak;
                    let xt_mid_w = self.tip_disp_m + h * vt_mid_w;
                    let q_t0 = sigma * (xb_mid - xt_mid_w);
                    let delta_0 = q_t0.max(0.5 * self.slip_threshold_n / k_tip).max(1.0e-5);
                    let a_tip = self.clamped_slip_width_m();
                    // Hertzian circle-contact chord half-width capped by physical bevel width.
                    let a_eff = (2.0 * a_tip * delta_0).sqrt().min(a_tip);
                    let h_bevel = delta_0.max(MIN_BEVEL_SLOPE * a_eff);
                    let kc = self.slip_threshold_n / (delta_0 * delta_0.sqrt());
                    let eta_c = if self.lossless_audit {
                        0.0
                    } else {
                        (c_eff / self.slip_threshold_n.max(1.0e-4)) * 0.20
                    };
                    let v_c0 = 0.4 * self.slip_threshold_n * delta_0;
                    self.phase = PluckPhase::BevelSlide;
                    self.slip_dir = sigma;
                    self.slip_s_m = 0.0;
                    self.contact_delta0_m = delta_0;
                    self.bevel_eff_width_m = a_eff;
                    self.bevel_height_m = h_bevel;
                    self.contact_kc = kc;
                    self.contact_eta = eta_c;
                    self.r_sav = (2.0 * (v_c0 + CONTACT_SAV_SHIFT_C0)).sqrt();
                    f_peak
                } else {
                    f_unc_w
                };
                let vt_mid_w = vt_free_w - y_tip * f_applied;
                let xt_mid_w = self.tip_disp_m + h * vt_mid_w;
                self.tip_vel_m_s = 2.0 * vt_mid_w - self.tip_vel_m_s;
                self.tip_disp_m = 2.0 * xt_mid_w - self.tip_disp_m;
                f_applied
            }
            PluckPhase::BevelSlide => {
                let sigma = self.slip_dir;
                let vb_s = sigma * self.finger_vel_m_s;
                let vt_free = sigma * vt_free_w;
                let xt_free = sigma * xt_free_w;
                let w_f = sigma * w_free_w;
                let v_f = sigma * v_free_w;
                let v_slide = (vb_s - v_f).abs().max(0.5 * vb_s.abs()).max(0.05);
                let s_mid = self.slip_s_m + h * v_slide;
                let u = s_mid / self.bevel_eff_width_m;
                let rt = u.hypot(1.0);
                // Cancellation-free hyperbolic rounded-wedge bevel: `H_b * (sqrt(1 + u^2) - 1)`.
                let recess = self.bevel_height_m * (u * u / (1.0 + rt));
                let dr_ds = (self.bevel_height_m / self.bevel_eff_width_m) * (u / rt);
                let cos_th = 1.0 / dr_ds.hypot(1.0);
                let delta_pred = (xt_free - w_f) + self.contact_delta0_m - recess;

                if delta_pred <= 0.0 {
                    self.tip_vel_m_s = 2.0 * vt_free_w - self.tip_vel_m_s;
                    self.tip_disp_m = 2.0 * xt_free_w - self.tip_disp_m;
                    self.engaged = false;
                    self.clear_active_state();
                    vert_bank.reflect_state_simd();
                    horiz_bank.reflect_state_simd();
                    return (0.0, 0.0);
                }

                // Exact chain-rule DEQ-SAV unilateral Hertzian + Hunt-Crossley midpoint solve.
                let v_delta_0 = (vt_free - v_f) - dr_ds * v_slide;
                let y_comb = y_tip + h * y_eff;
                let dv = self.contact_kc * delta_pred * delta_pred.sqrt();
                let v_pot = 0.4 * dv * delta_pred;
                let g_star = dv / (2.0 * (v_pot + CONTACT_SAV_SHIFT_C0)).sqrt();
                let r_hc = if self.lossless_audit {
                    0.0
                } else {
                    self.contact_eta * dv
                };
                let yc = y_comb * cos_th;
                let v_delta_mid =
                    (v_delta_0 - yc * g_star * self.r_sav) / (1.0 + yc * (h * g_star * g_star + r_hc));
                let r_mid = self.r_sav + h * g_star * v_delta_mid;
                let f_n = g_star * r_mid + r_hc * v_delta_mid;

                let detach = r_mid <= 0.0
                    || f_n <= 0.0
                    || (!self.lossless_audit
                        && !van_walstijn_contact_guard(
                            delta_pred,
                            self.r_sav,
                            r_mid,
                            CONTACT_SAV_SHIFT_C0,
                        ));
                if detach {
                    self.tip_vel_m_s = 2.0 * vt_free_w - self.tip_vel_m_s;
                    self.tip_disp_m = 2.0 * xt_free_w - self.tip_disp_m;
                    self.engaged = false;
                    self.clear_active_state();
                    vert_bank.reflect_state_simd();
                    horiz_bank.reflect_state_simd();
                    return (0.0, 0.0);
                }

                let f_applied = sigma * (cos_th * f_n);
                self.r_sav += dt * g_star * v_delta_mid;
                let vt_mid_w = vt_free_w - y_tip * f_applied;
                let xt_mid_w = self.tip_disp_m + h * vt_mid_w;
                self.tip_vel_m_s = 2.0 * vt_mid_w - self.tip_vel_m_s;
                self.tip_disp_m = 2.0 * xt_mid_w - self.tip_disp_m;
                self.slip_s_m += v_slide * dt;
                f_applied
            }
            PluckPhase::Idle => unreachable!("handled above"),
        };

        let fv = cos_a * f_axis;
        let fh = sin_a * f_axis;
        vert_bank.scatter_and_reflect_simd(vert_access, fv, dt);
        horiz_bank.scatter_and_reflect_simd(horiz_access, fh, dt);
        (fv, fh)
    }

    /// Stored cantilever kinetic + bending potential + DEQ-SAV contact potential energy (`J`;
    /// strictly `0.0` once detached).
    #[inline]
    pub fn hamiltonian_energy_j(&self) -> f64 {
        if !self.engaged || self.phase == PluckPhase::Idle {
            return 0.0;
        }
        let q_tip = self.finger_pos_m - self.tip_disp_m;
        let e_tip = 0.5 * self.tip_mass_kg * self.tip_vel_m_s * self.tip_vel_m_s
            + 0.5 * self.stiffness_k.max(1.0) * q_tip * q_tip;
        let e_contact = if self.phase == PluckPhase::BevelSlide {
            (0.5 * self.r_sav * self.r_sav - CONTACT_SAV_SHIFT_C0).max(0.0)
        } else {
            0.0
        };
        e_tip + e_contact
    }
}
