//! 2-DOF hammer-shank + 7-pt C2 wool-crown Itoh-Abe discrete-gradient hammer contact.
//!
//! Preserves exact quintic C2 felt transition and dual-time-constant viscoelastic
//! hysteresis needed for ConcertPiano `233b249` parity and `< 1e-11` lossless drift.

use crate::phs::{ModalAccess, ModalBank};

/// Number of spatial quadrature points across the curved piano hammer wool crown.
pub const CROWN_QUAD_PTS: usize = 7;

/// 2-DOF hammer-shank + 7-pt C2 wool-crown Itoh-Abe discrete-gradient hammer contact.
#[derive(Clone, Debug)]
pub struct HammerAction2Dof {
    /// Hammer head displacement `u_h` (`m`).
    pub head_u: f64,
    /// Hammer head velocity `v_h` (`m / s`).
    pub head_v: f64,
    /// Flexible hammer shank displacement `u_s` (`m`).
    pub shank_u: f64,
    /// Flexible hammer shank velocity `v_s` (`m / s`).
    pub shank_v: f64,
    /// Hammer head effective mass (`kg`).
    pub head_mass_kg: f64,
    /// Hammer shank effective mass (`kg`).
    pub shank_mass_kg: f64,
    /// Shank bending stiffness (`N / m`).
    pub shank_k_n_m: f64,
    /// Shank viscous damping (`N * s / m`).
    pub shank_c_ns_m: f64,
    /// Parabolic crown profile offsets (`m >= 0`) at each quadrature point.
    pub crown_profile_m: [f64; CROWN_QUAD_PTS],
    /// Positive quadrature weights summing to `1.0`.
    pub crown_weights: [f64; CROWN_QUAD_PTS],
    /// Reference felt force (`N`) at reference compression `felt_u_ref_m`.
    pub felt_f_ref_n: f64,
    /// Reference felt compression (`m`).
    pub felt_u_ref_m: f64,
    /// Felt power-law exponent `p` (`> 1.0`).
    pub felt_p: f64,
    /// Quintic C2 smoothstep transition depth (`m`).
    pub felt_c2_transition_m: f64,
    /// Fast hereditary felt hysteresis coefficient (`0` in lossless audit).
    pub hyst_fast: f64,
    /// Slow hereditary felt hysteresis coefficient (`0` in lossless audit).
    pub hyst_slow: f64,
    /// Fast relaxation time constant (`s`).
    pub tau_fast_s: f64,
    /// Slow relaxation time constant (`s`).
    pub tau_slow_s: f64,
    /// Fast internal felt memory states at the 7 crown quadrature points.
    pub felt_r_fast: [f64; CROWN_QUAD_PTS],
    /// Slow internal felt memory states at the 7 crown quadrature points.
    pub felt_r_slow: [f64; CROWN_QUAD_PTS],
    /// Last stored felt elastic potential across the 7 crown points (`J`).
    pub last_felt_energy_j: f64,
    /// Whether the hammer is currently launched toward/interacting with the string.
    pub active: bool,
    /// Lossless Hamiltonian audit flag (zeros shank damping and felt hysteresis).
    pub lossless_audit: bool,
    /// Step execution counter for Gate G9 verification.
    pub steps_executed: u64,
}

impl Default for HammerAction2Dof {
    fn default() -> Self {
        Self {
            head_u: 0.0,
            head_v: 0.0,
            shank_u: 0.0,
            shank_v: 0.0,
            head_mass_kg: 0.0095,
            shank_mass_kg: 0.0022,
            shank_k_n_m: 1.8e5,
            shank_c_ns_m: 0.35,
            crown_profile_m: [9e-5, 4e-5, 1e-5, 0.0, 1e-5, 4e-5, 9e-5],
            crown_weights: [0.06, 0.14, 0.20, 0.20, 0.20, 0.14, 0.06],
            felt_f_ref_n: 30.0,
            felt_u_ref_m: 1.0e-3,
            felt_p: 2.6,
            felt_c2_transition_m: 8.0e-5,
            hyst_fast: 0.22,
            hyst_slow: 0.12,
            tau_fast_s: 2.5e-4,
            tau_slow_s: 3.0e-3,
            felt_r_fast: [0.0; CROWN_QUAD_PTS],
            felt_r_slow: [0.0; CROWN_QUAD_PTS],
            last_felt_energy_j: 0.0,
            active: false,
            lossless_audit: false,
            steps_executed: 0,
        }
    }
}

impl HammerAction2Dof {
    /// Launches the 2-DOF hammer-shank toward the string at initial velocity `vel_m_s`.
    pub fn launch(&mut self, vel_m_s: f64) {
        self.head_u = 0.0;
        self.head_v = vel_m_s;
        self.shank_u = 0.0;
        self.shank_v = vel_m_s;
        self.felt_r_fast = [0.0; CROWN_QUAD_PTS];
        self.felt_r_slow = [0.0; CROWN_QUAD_PTS];
        self.last_felt_energy_j = 0.0;
        self.active = true;
    }

    /// Resets dynamic hammer state without allocation.
    pub fn reset(&mut self) {
        self.head_u = 0.0;
        self.head_v = 0.0;
        self.shank_u = 0.0;
        self.shank_v = 0.0;
        self.felt_r_fast = [0.0; CROWN_QUAD_PTS];
        self.felt_r_slow = [0.0; CROWN_QUAD_PTS];
        self.last_felt_energy_j = 0.0;
        self.active = false;
    }

    /// Evaluates the exact C2 wool-crown felt potential and derivatives `(U, dU/dd, d^2U/dd^2)`.
    pub fn eval_felt_u_du(&self, d_val: f64, rf: f64, rs: f64, wq: f64) -> (f64, f64, f64) {
        if d_val <= 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let u_ref = self.felt_u_ref_m.max(1e-9);
        let inv_u_ref = 1.0 / u_ref;
        let p = self.felt_p;
        let nd = d_val * inv_u_ref;
        let u0 = (self.felt_f_ref_n * u_ref / (p + 1.0)) * nd.powf(p + 1.0);
        let du0 = self.felt_f_ref_n * nd.powf(p);
        let d2u0 = (self.felt_f_ref_n * p * inv_u_ref) * nd.powf(p - 1.0);
        let (u_el, du_el, d2u_el) = if self.felt_c2_transition_m > 1e-9 {
            let dt_c2 = self.felt_c2_transition_m;
            let inv_den = 1.0 / (d_val + dt_c2);
            let s = d_val * inv_den;
            let q5 = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);
            let dq5 = 30.0 * s * s * (1.0 - s) * (1.0 - s);
            let d2q5 = 60.0 * s * (1.0 - s) * (1.0 - 2.0 * s);
            let ds = dt_c2 * inv_den * inv_den;
            let d2s = -2.0 * dt_c2 * inv_den * inv_den * inv_den;
            (
                u0 * q5,
                du0 * q5 + u0 * dq5 * ds,
                (d2u0 * q5 + 2.0 * du0 * dq5 * ds + u0 * (d2q5 * ds * ds + dq5 * d2s)).max(0.0),
            )
        } else {
            (u0, du0, d2u0)
        };
        if self.lossless_audit || (self.hyst_fast == 0.0 && self.hyst_slow == 0.0) {
            return (wq * u_el, wq * du_el, wq * d2u_el);
        }
        let k_f = self.hyst_fast * self.felt_f_ref_n * u_ref;
        let k_s = self.hyst_slow * self.felt_f_ref_n * u_ref;
        let q_exp = 0.5 * (p + 1.0);
        let psi = nd.powf(q_exp);
        let dpsi = q_exp * inv_u_ref * nd.powf(q_exp - 1.0);
        let ov_f = (psi - rf).max(0.0);
        let ov_s = (psi - rs).max(0.0);
        let u_m = 0.5 * k_f * ov_f * ov_f + 0.5 * k_s * ov_s * ov_s;
        let du_m = (k_f * ov_f + k_s * ov_s) * dpsi;
        let k_act = if psi > rf { k_f } else { 0.0 } + if psi > rs { k_s } else { 0.0 };
        (
            wq * (u_el + u_m),
            wq * (du_el + du_m),
            wq * (d2u_el + k_act * dpsi * dpsi),
        )
    }

    /// Advances one exact midpoint 2-DOF hammer + 7-pt Itoh-Abe discrete-gradient step on `bank`.
    pub fn step_contact_modal(
        &mut self,
        bank: &mut ModalBank,
        crown_accesses: &[ModalAccess; CROWN_QUAD_PTS],
        dt: f64,
    ) -> f64 {
        self.steps_executed += 1;
        let (hs_free, c_uh, c_vh, c_us, c_vs) = self.predict_hammer_shank_midpoint(dt);
        let mut w_minus = [0.0_f64; CROWN_QUAD_PTS];
        for q in 0..CROWN_QUAD_PTS {
            w_minus[q] = bank.current_port_displacement(&crown_accesses[q]);
        }
        bank.predict_midpoint_simd(dt);
        let (d_minus, d_free_plus, u_minus, any_contact) =
            self.evaluate_crown_predictions(bank, crown_accesses, &w_minus, hs_free[0], dt);
        if !any_contact {
            self.head_u = hs_free[0];
            self.head_v = hs_free[1];
            self.shank_u = hs_free[2];
            self.shank_v = hs_free[3];
            bank.reflect_state_simd();
            self.last_felt_energy_j = 0.0;
            return 0.0;
        }
        let mut c_mat = [[0.0_f64; CROWN_QUAD_PTS]; CROWN_QUAD_PTS];
        let half_dt2 = 0.5 * dt * dt;
        for a in 0..CROWN_QUAD_PTS {
            for b in 0..CROWN_QUAD_PTS {
                c_mat[a][b] =
                    c_uh + half_dt2 * bank.port_mobility(&crown_accesses[a], &crown_accesses[b]);
            }
        }
        let (d_sol, f_sol) = self.solve_itoh_abe_7pt(&d_minus, &d_free_plus, &u_minus, &c_mat);
        let f_sum: f64 = f_sol.iter().sum();
        self.head_u = hs_free[0] - c_uh * f_sum;
        self.head_v = hs_free[1] - c_vh * f_sum;
        self.shank_u = hs_free[2] - c_us * f_sum;
        self.shank_v = hs_free[3] - c_vs * f_sum;
        for q in 0..CROWN_QUAD_PTS {
            bank.scatter_midpoint_simd(&crown_accesses[q], f_sol[q], dt);
        }
        bank.reflect_state_simd();
        self.update_felt_energy_and_memory(&d_sol, dt);
        f_sum
    }

    /// Stored kinetic + shank spring + felt potential energy in joules.
    pub fn hamiltonian_energy_j(&self) -> f64 {
        let e_kin = 0.5 * self.head_mass_kg * self.head_v * self.head_v
            + 0.5 * self.shank_mass_kg * self.shank_v * self.shank_v;
        let du = self.head_u - self.shank_u;
        e_kin + 0.5 * self.shank_k_n_m * du * du + self.last_felt_energy_j
    }

    fn evaluate_crown_predictions(
        &self,
        bank: &ModalBank,
        crown_accesses: &[ModalAccess; CROWN_QUAD_PTS],
        w_minus: &[f64; CROWN_QUAD_PTS],
        head_u_free: f64,
        dt: f64,
    ) -> (
        [f64; CROWN_QUAD_PTS],
        [f64; CROWN_QUAD_PTS],
        [f64; CROWN_QUAD_PTS],
        bool,
    ) {
        let mut d_minus = [0.0_f64; CROWN_QUAD_PTS];
        let mut d_free_plus = [0.0_f64; CROWN_QUAD_PTS];
        let mut u_minus = [0.0_f64; CROWN_QUAD_PTS];
        let mut any_contact = false;
        for q in 0..CROWN_QUAD_PTS {
            let w_free = w_minus[q] + dt * bank.gather_port_velocity(&crown_accesses[q]);
            let dm = self.head_u - w_minus[q] - self.crown_profile_m[q];
            let df = head_u_free - w_free - self.crown_profile_m[q];
            d_minus[q] = dm;
            d_free_plus[q] = df;
            let (um, _, _) = self.eval_felt_u_du(
                dm,
                self.felt_r_fast[q],
                self.felt_r_slow[q],
                self.crown_weights[q],
            );
            u_minus[q] = um;
            if dm > 0.0 || df > 0.0 {
                any_contact = true;
            }
        }
        (d_minus, d_free_plus, u_minus, any_contact)
    }

    fn update_felt_energy_and_memory(&mut self, d_sol: &[f64; CROWN_QUAD_PTS], dt: f64) {
        let mut felt_e = 0.0_f64;
        for (q, &dp) in d_sol.iter().enumerate() {
            let (up, _, _) = self.eval_felt_u_du(
                dp,
                self.felt_r_fast[q],
                self.felt_r_slow[q],
                self.crown_weights[q],
            );
            felt_e += up;
            if !self.lossless_audit {
                let psi =
                    (dp.max(0.0) / self.felt_u_ref_m.max(1e-9)).powf(0.5 * (self.felt_p + 1.0));
                let af = 1.0 - (-dt / self.tau_fast_s.max(1e-6)).exp();
                let as_ = 1.0 - (-dt / self.tau_slow_s.max(1e-6)).exp();
                self.felt_r_fast[q] += af * (psi - self.felt_r_fast[q]);
                self.felt_r_slow[q] += as_ * (psi - self.felt_r_slow[q]);
            }
        }
        self.last_felt_energy_j = felt_e;
    }

    fn predict_hammer_shank_midpoint(&self, dt: f64) -> ([f64; 4], f64, f64, f64, f64) {
        let hh = 0.5 * dt;
        let ks = hh * self.shank_k_n_m;
        let cs = if self.lossless_audit {
            0.0
        } else {
            hh * self.shank_c_ns_m
        };
        let a4 = [
            [1.0, -hh, 0.0, 0.0],
            [ks, self.head_mass_kg + cs, -ks, -cs],
            [0.0, 0.0, 1.0, -hh],
            [-ks, -cs, ks, self.shank_mass_kg + cs],
        ];
        let b4 = [
            [1.0, hh, 0.0, 0.0],
            [-ks, self.head_mass_kg - cs, ks, cs],
            [0.0, 0.0, 1.0, hh],
            [ks, cs, -ks, self.shank_mass_kg - cs],
        ];
        let inv = invert_4x4(a4);
        let hs0 = [self.head_u, self.head_v, self.shank_u, self.shank_v];
        let mut rhs = [0.0_f64; 4];
        for r in 0..4 {
            rhs[r] = b4[r][0] * hs0[0] + b4[r][1] * hs0[1] + b4[r][2] * hs0[2] + b4[r][3] * hs0[3];
        }
        let mut free = [0.0_f64; 4];
        for r in 0..4 {
            free[r] =
                inv[r][0] * rhs[0] + inv[r][1] * rhs[1] + inv[r][2] * rhs[2] + inv[r][3] * rhs[3];
        }
        (
            free,
            dt * inv[0][1],
            dt * inv[1][1],
            dt * inv[2][1],
            dt * inv[3][1],
        )
    }

    fn solve_itoh_abe_7pt(
        &self,
        d_minus: &[f64; CROWN_QUAD_PTS],
        d_free: &[f64; CROWN_QUAD_PTS],
        u_minus: &[f64; CROWN_QUAD_PTS],
        c_mat: &[[f64; CROWN_QUAD_PTS]; CROWN_QUAD_PTS],
    ) -> ([f64; CROWN_QUAD_PTS], [f64; CROWN_QUAD_PTS]) {
        let mut d_sol = *d_free;
        for q in 0..CROWN_QUAD_PTS {
            d_sol[q] = d_free[q].min(d_minus[q].max(0.0) + 2.5e-5);
        }
        let mut f_sol = [0.0_f64; CROWN_QUAD_PTS];
        for _ in 0..40 {
            let mut df_dd = [0.0_f64; CROWN_QUAD_PTS];
            for q in 0..CROWN_QUAD_PTS {
                let (fs, dfs) = self.itoh_abe_force_deriv(d_sol[q], d_minus[q], u_minus[q], q);
                f_sol[q] = fs;
                df_dd[q] = dfs;
            }
            let mut res = [0.0_f64; CROWN_QUAD_PTS];
            let mut max_err = 0.0_f64;
            for a in 0..CROWN_QUAD_PTS {
                let mut cf = 0.0_f64;
                for b in 0..CROWN_QUAD_PTS {
                    cf += c_mat[a][b] * f_sol[b];
                }
                res[a] = d_sol[a] + cf - d_free[a];
                max_err = max_err.max(res[a].abs());
            }
            if max_err < 1e-13 {
                break;
            }
            let step = solve_7x7_jacobian(c_mat, &df_dd, &res);
            for q in 0..CROWN_QUAD_PTS {
                d_sol[q] -= step[q];
            }
        }
        for q in 0..CROWN_QUAD_PTS {
            f_sol[q] = self
                .itoh_abe_force_deriv(d_sol[q], d_minus[q], u_minus[q], q)
                .0;
        }
        (d_sol, f_sol)
    }

    fn itoh_abe_force_deriv(&self, dp: f64, dm: f64, um: f64, q: usize) -> (f64, f64) {
        let (up, dup, d2up) = self.eval_felt_u_du(
            dp,
            self.felt_r_fast[q],
            self.felt_r_slow[q],
            self.crown_weights[q],
        );
        let diff = dp - dm;
        if diff.abs() > 1e-12 {
            let fs = (up - um) / diff;
            (fs, ((dup - fs) / diff).max(0.0))
        } else {
            (dup, d2up.max(0.0))
        }
    }
}

fn invert_4x4(a: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut aug = [[0.0_f64; 8]; 4];
    for r in 0..4 {
        aug[r][..4].copy_from_slice(&a[r]);
        aug[r][4 + r] = 1.0;
    }
    for col in 0..4 {
        let mut piv = col;
        for r in (col + 1)..4 {
            if aug[r][col].abs() > aug[piv][col].abs() {
                piv = r;
            }
        }
        aug.swap(col, piv);
        let div = aug[col][col];
        for val in &mut aug[col] {
            *val /= div;
        }
        for r in 0..4 {
            if r != col {
                let f = aug[r][col];
                for c in 0..8 {
                    aug[r][c] -= f * aug[col][c];
                }
            }
        }
    }
    let mut inv = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        inv[r].copy_from_slice(&aug[r][4..8]);
    }
    inv
}

fn solve_7x7_jacobian(
    c_mat: &[[f64; CROWN_QUAD_PTS]; CROWN_QUAD_PTS],
    df_dd: &[f64; CROWN_QUAD_PTS],
    res: &[f64; CROWN_QUAD_PTS],
) -> [f64; CROWN_QUAD_PTS] {
    let mut j = [[0.0_f64; CROWN_QUAD_PTS + 1]; CROWN_QUAD_PTS];
    for r in 0..CROWN_QUAD_PTS {
        for c in 0..CROWN_QUAD_PTS {
            j[r][c] = c_mat[r][c] * df_dd[c] + if r == c { 1.0 + 1e-15 } else { 0.0 };
        }
        j[r][CROWN_QUAD_PTS] = res[r];
    }
    for col in 0..CROWN_QUAD_PTS {
        let mut piv = col;
        for r in (col + 1)..CROWN_QUAD_PTS {
            if j[r][col].abs() > j[piv][col].abs() {
                piv = r;
            }
        }
        j.swap(col, piv);
        let div = j[col][col];
        if div.abs() <= 1e-24 {
            continue;
        }
        for val in &mut j[col][col..=CROWN_QUAD_PTS] {
            *val /= div;
        }
        for r in 0..CROWN_QUAD_PTS {
            if r != col {
                let f = j[r][col];
                for c in col..=CROWN_QUAD_PTS {
                    j[r][c] -= f * j[col][c];
                }
            }
        }
    }
    let mut out = [0.0_f64; CROWN_QUAD_PTS];
    for r in 0..CROWN_QUAD_PTS {
        out[r] = j[r][CROWN_QUAD_PTS];
    }
    out
}
