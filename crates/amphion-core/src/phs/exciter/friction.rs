//! Guaranteed-passive finite-width Dupont elasto-plastic bow ribbon (Theorem 2).
//!
//! Implements velocity-modulated bristle damping
//! `sigma_1* = min(sigma_1_base, 4 * sigma_0 / (gamma* + eps))`
//! (Matusiak, Chatziioannou & van Walstijn, Frontiers in Signal Processing 2025)
//! coupled directly into [`DiracJunction::solve_schur_ports`] with optional
//! scalar fixed-point refinements inside the tiny `K_b x K_b` port system.

use crate::phs::{DiracJunction, ModalAccess, ModalBank, SchurPortWorkspace};
use std::f64::consts::PI;

/// Maximum finite-width bow ribbon quadrature points (`K_b in 1..=5`).
pub const MAX_RIBBON_POINTS: usize = 5;

/// Compatibility alias matching RFC §2.5 naming.
pub type BowRibbonState = ElastoPlasticBowRibbon;

/// Exact per-step power balance telemetry returned by [`ElastoPlasticBowRibbon::step_with_modal`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BowStepPower {
    /// Midpoint friction forces `f_j` (`N`) applied to the string at each ribbon point.
    pub forces_n: [f64; MAX_RIBBON_POINTS],
    /// Solved midpoint relative velocities `v_bow - v_str_j` (`m / s`).
    pub v_rel_mid: [f64; MAX_RIBBON_POINTS],
    /// Mechanical power work injected by the moving bow `dt * sum_j f_j * v_bow` (`J`).
    pub external_work_j: f64,
    /// Exact bristle + viscous tribology dissipation over the step (`J >= 0`).
    pub bristle_dissipated_j: f64,
    /// Exact modal bank damping dissipation over the step (`J >= 0`).
    pub modal_dissipated_j: f64,
    /// Fraction of ribbon points currently in elastic stiction (`alpha < 0.5`).
    pub stick_fraction: f64,
}

/// Finite-width `K_b`-point guaranteed-passive Dupont elasto-plastic bow ribbon (`K_b = 1, 3, 5`).
#[derive(Clone, Debug)]
pub struct ElastoPlasticBowRibbon {
    /// Active ribbon contact points (`1..=5`).
    pub n_points: usize,
    /// Positive quadrature weights summing to `1.0`.
    pub weights: [f64; MAX_RIBBON_POINTS],
    /// Bristle elastic stiffness `sigma_0 > 0` (`N / m`).
    pub sigma_0: f64,
    /// Nominal bristle damping `sigma_1_base >= 0` (`N * s / m`).
    pub sigma_1_base: f64,
    /// Viscous rosin damping `sigma_2 >= 0` (`N * s / m`).
    pub sigma_2: f64,
    /// Static friction coefficient `mu_s`.
    pub mu_s: f64,
    /// Dynamic sliding friction coefficient `mu_d <= mu_s`.
    pub mu_d: f64,
    /// Stribeck characteristic slip velocity `v_s > 0` (`m / s`).
    pub v_stribeck: f64,
    /// Breakaway ratio `z_ba / z_ss` in `(0.0, 1.0)` (typically `0.7`).
    pub breakaway_ratio: f64,
    /// Total normal bow force `F_B >= 0` (`N`).
    pub bow_force_n: f64,
    /// Prescribed bow hair velocity `v_B` (`m / s`).
    pub bow_vel_m_s: f64,
    /// Optional scalar refinements (`0..=2`) inside the tiny `K_b x K_b` Schur port solve.
    pub refinement_iters: usize,
    /// Bristle deflection states `z_j` (`m`).
    pub z: [f64; MAX_RIBBON_POINTS],
    /// Lossless audit flag (forces purely elastic zero-creep bristles with `sigma_1 = sigma_2 = 0`).
    pub lossless_audit: bool,
    /// Step execution counter for Gate G9 verification.
    pub steps_executed: u64,
    ws: Box<SchurPortWorkspace>,
}

impl ElastoPlasticBowRibbon {
    /// Creates a 3-point finite-width cello/violin elasto-plastic bow ribbon with verified SI defaults.
    pub fn new(n_points: usize) -> Self {
        let count = n_points.clamp(1, MAX_RIBBON_POINTS);
        let weights = match count {
            1 => [1.0, 0.0, 0.0, 0.0, 0.0],
            2 => [0.5, 0.5, 0.0, 0.0, 0.0],
            3 => [0.25, 0.50, 0.25, 0.0, 0.0],
            4 => [0.15, 0.35, 0.35, 0.15, 0.0],
            _ => [0.10, 0.20, 0.40, 0.20, 0.10],
        };
        Self {
            n_points: count,
            weights,
            sigma_0: 1.0e4,
            sigma_1_base: 1.8,
            sigma_2: 0.08,
            mu_s: 1.10,
            mu_d: 0.35,
            v_stribeck: 0.15,
            breakaway_ratio: 0.70,
            bow_force_n: 0.8,
            bow_vel_m_s: 0.2,
            refinement_iters: 1,
            z: [0.0; MAX_RIBBON_POINTS],
            lossless_audit: false,
            steps_executed: 0,
            ws: Box::new(SchurPortWorkspace::new(count)),
        }
    }

    /// Resets bristle deflections without allocating.
    pub fn reset(&mut self) {
        self.z = [0.0; MAX_RIBBON_POINTS];
    }

    /// Computes closed-form passive port impedance `Z_bow* > 0`, memory force `f_mem^n`,
    /// creep rate `gamma* >= 0`, and bounded damping `sigma_1*` per Theorem 2.
    pub fn evaluate_passive_port_full(
        &self,
        v_rel_pred: &[f64; MAX_RIBBON_POINTS],
        dt: f64,
        out_z_bow: &mut [f64; MAX_RIBBON_POINTS],
        out_f_mem: &mut [f64; MAX_RIBBON_POINTS],
        out_gamma: &mut [f64; MAX_RIBBON_POINTS],
        out_sigma1: &mut [f64; MAX_RIBBON_POINTS],
    ) {
        let h = 0.5 * dt;
        for j in 0..self.n_points {
            let f_bj = (self.weights[j] * self.bow_force_n).max(0.0);
            if f_bj <= 1e-12 {
                out_z_bow[j] = 0.0;
                out_f_mem[j] = 0.0;
                out_gamma[j] = 0.0;
                out_sigma1[j] = 0.0;
                continue;
            }
            let vr = v_rel_pred[j];
            let zj = self.z[j];
            let (gamma, sigma1_eff, sigma2_eff) = if self.lossless_audit {
                (0.0, 0.0, 0.0)
            } else {
                let ratio = vr / self.v_stribeck.max(1e-6);
                let mu = self.mu_d + (self.mu_s - self.mu_d) * (-ratio * ratio).exp();
                let z_ss = (f_bj * mu / self.sigma_0).max(1e-12);
                let z_ba = self.breakaway_ratio * z_ss;
                let alpha = dupont_alpha(zj, vr, z_ba, z_ss);
                let g = alpha * vr.abs() / z_ss;
                // Theorem 2 exact passivity bound: sigma_1* <= 4 * sigma_0 / (gamma* + eps).
                let s1 = self.sigma_1_base.min(4.0 * self.sigma_0 / (g + 1e-12));
                (g, s1, self.sigma_2)
            };
            let denom = 1.0 + h * gamma;
            out_gamma[j] = gamma;
            out_sigma1[j] = sigma1_eff;
            out_z_bow[j] = (h * self.sigma_0 + sigma1_eff) / denom + sigma2_eff;
            out_f_mem[j] = ((self.sigma_0 - sigma1_eff * gamma) / denom) * zj;
        }
    }

    /// Computes closed-form passive port impedance `Z_bow*`, memory force `f_mem^n`, and `gamma*`.
    pub fn evaluate_passive_port(
        &self,
        v_rel_pred: &[f64; MAX_RIBBON_POINTS],
        dt: f64,
        out_z_bow: &mut [f64; MAX_RIBBON_POINTS],
        out_f_mem: &mut [f64; MAX_RIBBON_POINTS],
        out_gamma: &mut [f64; MAX_RIBBON_POINTS],
    ) {
        let mut s1 = [0.0_f64; MAX_RIBBON_POINTS];
        self.evaluate_passive_port_full(v_rel_pred, dt, out_z_bow, out_f_mem, out_gamma, &mut s1);
    }

    /// Advances bristle deflections `z_j^{n+1}` after the Schur solve returns `v_rel_mid`.
    pub fn commit_bristles(
        &mut self,
        v_rel_mid: &[f64; MAX_RIBBON_POINTS],
        gamma: &[f64; MAX_RIBBON_POINTS],
        dt: f64,
    ) {
        let h = 0.5 * dt;
        for j in 0..self.n_points {
            let denom = 1.0 + h * gamma[j];
            self.z[j] = ((1.0 - h * gamma[j]) * self.z[j] + dt * v_rel_mid[j]) / denom;
        }
    }

    /// Advances one coupled finite-width bow ribbon + [`ModalBank`] step via [`DiracJunction::solve_schur_ports`].
    ///
    /// Returns exact [`BowStepPower`] obeying Theorem 2 discrete power balance to machine precision.
    pub fn step_with_modal(
        &mut self,
        bank: &mut ModalBank,
        accesses: &[ModalAccess],
        dt: f64,
    ) -> BowStepPower {
        self.steps_executed += 1;
        let p = self.n_points.min(accesses.len()).min(MAX_RIBBON_POINTS);
        if p == 0 {
            bank.step_exact_simd(None);
            return BowStepPower::default();
        }
        let h = 0.5 * dt;
        bank.predict_midpoint_simd(dt);
        let mut v_s0 = [0.0_f64; MAX_RIBBON_POINTS];
        let mut y_mat = [[0.0_f64; MAX_RIBBON_POINTS]; MAX_RIBBON_POINTS];
        for i in 0..p {
            v_s0[i] = bank.gather_port_velocity(&accesses[i]);
            for j in 0..p {
                y_mat[i][j] = bank.port_mobility(&accesses[i], &accesses[j]);
            }
        }
        let mut v_rel_pred = [0.0_f64; MAX_RIBBON_POINTS];
        for i in 0..p {
            v_rel_pred[i] = self.bow_vel_m_s - v_s0[i];
        }
        let mut z_bow = [0.0_f64; MAX_RIBBON_POINTS];
        let mut f_mem = [0.0_f64; MAX_RIBBON_POINTS];
        let mut gamma = [0.0_f64; MAX_RIBBON_POINTS];
        let mut sigma1 = [0.0_f64; MAX_RIBBON_POINTS];

        let passes = 1 + self.refinement_iters.min(2);
        for _ in 0..passes {
            self.evaluate_passive_port_full(
                &v_rel_pred,
                dt,
                &mut z_bow,
                &mut f_mem,
                &mut gamma,
                &mut sigma1,
            );
            self.ws.clear(p);
            for i in 0..p {
                let mut y_fmem = 0.0_f64;
                for j in 0..p {
                    self.ws.y_port[i][j] = y_mat[i][j];
                    y_fmem += y_mat[i][j] * f_mem[j];
                }
                self.ws.w0[i] = (self.bow_vel_m_s - v_s0[i]) - h * y_fmem;
                self.ws.add_passive_impedance(i, z_bow[i]);
            }
            DiracJunction::solve_schur_ports(&mut self.ws, dt);
            v_rel_pred[..p].copy_from_slice(&self.ws.w_sol[..p]);
        }

        let z_old = self.z;
        self.commit_bristles(&v_rel_pred, &gamma, dt);
        self.finalize_power_and_scatter(
            bank,
            accesses,
            p,
            dt,
            &z_old,
            &v_rel_pred,
            &z_bow,
            &f_mem,
            &gamma,
            &sigma1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_power_and_scatter(
        &self,
        bank: &mut ModalBank,
        accesses: &[ModalAccess],
        p: usize,
        dt: f64,
        z_old: &[f64; MAX_RIBBON_POINTS],
        v_rel_mid: &[f64; MAX_RIBBON_POINTS],
        z_bow: &[f64; MAX_RIBBON_POINTS],
        f_mem: &[f64; MAX_RIBBON_POINTS],
        gamma: &[f64; MAX_RIBBON_POINTS],
        sigma1: &[f64; MAX_RIBBON_POINTS],
    ) -> BowStepPower {
        let mut power = BowStepPower {
            v_rel_mid: *v_rel_mid,
            ..BowStepPower::default()
        };
        let mut stick_count = 0_usize;
        let sigma2_eff = if self.lossless_audit {
            0.0
        } else {
            self.sigma_2
        };
        for i in 0..p {
            let f_i = z_bow[i] * v_rel_mid[i] + f_mem[i];
            power.forces_n[i] = f_i;
            power.external_work_j += dt * f_i * self.bow_vel_m_s;
            let z_mid = 0.5 * (self.z[i] + z_old[i]);
            let dz_dt = (self.z[i] - z_old[i]) / dt;
            let d_quad = sigma1[i] * (dz_dt + 0.5 * gamma[i] * z_mid).powi(2)
                + gamma[i] * (self.sigma_0 - 0.25 * sigma1[i] * gamma[i]).max(0.0) * z_mid * z_mid
                + sigma2_eff * v_rel_mid[i] * v_rel_mid[i];
            power.bristle_dissipated_j += dt * d_quad;
            let f_bi = (self.weights[i] * self.bow_force_n).max(0.0);
            let ratio = v_rel_mid[i] / self.v_stribeck.max(1e-6);
            let mu = self.mu_d + (self.mu_s - self.mu_d) * (-ratio * ratio).exp();
            let z_ss = (f_bi * mu / self.sigma_0).max(1e-12);
            let alpha_i = dupont_alpha(z_old[i], v_rel_mid[i], self.breakaway_ratio * z_ss, z_ss);
            if alpha_i < 0.5 || v_rel_mid[i].abs() < 0.10 * self.bow_vel_m_s.abs() {
                stick_count += 1;
            }
            bank.scatter_midpoint_simd(&accesses[i], f_i, dt);
        }
        power.modal_dissipated_j = bank.midpoint_dissipation_j(dt);
        power.stick_fraction = stick_count as f64 / p as f64;
        bank.reflect_state_simd();
        power
    }

    /// Stored elastic bristle potential energy `0.5 * sigma_0 * sum_j z_j^2` (J).
    #[inline]
    pub fn hamiltonian_energy_j(&self) -> f64 {
        let mut e = 0.0_f64;
        for j in 0..self.n_points {
            e += 0.5 * self.sigma_0 * self.z[j] * self.z[j];
        }
        e
    }
}

/// Dupont et al. (2002) `C^1` elastic-to-plastic adhesion transition function `alpha(z, v) in [0, 1]`.
#[inline]
fn dupont_alpha(z: f64, v: f64, z_ba: f64, z_ss: f64) -> f64 {
    if z * v <= 0.0 || z.abs() <= z_ba {
        0.0
    } else if z.abs() >= z_ss {
        1.0
    } else {
        let frac = (z.abs() - z_ba) / (z_ss - z_ba).max(1e-15);
        0.5 * (1.0 - (PI * frac).cos())
    }
}
