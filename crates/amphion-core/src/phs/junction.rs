//! Power-preserving Dirac interconnection primitives and simultaneous `P <= 16`
//! singularity-free Woodbury / Schur-complement port solver (Theorem 1).

use crate::phs::{
    HelmholtzCavityPort, MAX_SCHUR_PORTS, ModalAccess, ModalBank, PrimitiveUsageCounters,
};

/// Stack-resident workspace for simultaneous `P <= MAX_SCHUR_PORTS` multiphysics port coupling.
#[derive(Clone, Debug)]
pub struct SchurPortWorkspace {
    /// Active port count (`0 <= n_ports <= MAX_SCHUR_PORTS`).
    pub n_ports: usize,
    /// Unconstrained predicted port flows `w_0 = V^T z_mid_0`.
    pub w0: [f64; MAX_SCHUR_PORTS],
    /// Symmetric positive-semidefinite port mobility matrix `Y_port = V^T A_0^{-1} U`.
    pub y_port: [[f64; MAX_SCHUR_PORTS]; MAX_SCHUR_PORTS],
    /// Port constitutive matrix `K(z*) = J_port(z*) - R_port(z*)` (skew + passive dissipative).
    pub k_port: [[f64; MAX_SCHUR_PORTS]; MAX_SCHUR_PORTS],
    /// Solved midpoint port flows `w`.
    pub w_sol: [f64; MAX_SCHUR_PORTS],
    /// Solved port efforts/forces `lambda = K(z*) * w`.
    pub lambda: [f64; MAX_SCHUR_PORTS],
    /// Solve execution counter for Gate G9 primitive-path verification.
    pub solves_executed: u64,
}

impl Default for SchurPortWorkspace {
    fn default() -> Self {
        Self::new(0)
    }
}

impl SchurPortWorkspace {
    /// Creates a zero-initialized workspace configured for `n_ports` active ports.
    pub const fn new(n_ports: usize) -> Self {
        Self {
            n_ports,
            w0: [0.0; MAX_SCHUR_PORTS],
            y_port: [[0.0; MAX_SCHUR_PORTS]; MAX_SCHUR_PORTS],
            k_port: [[0.0; MAX_SCHUR_PORTS]; MAX_SCHUR_PORTS],
            w_sol: [0.0; MAX_SCHUR_PORTS],
            lambda: [0.0; MAX_SCHUR_PORTS],
            solves_executed: 0,
        }
    }

    /// Returns Gate G9 runtime usage counters for this Schur port workspace.
    #[inline]
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        PrimitiveUsageCounters {
            dirac_junction_solves: self.solves_executed,
            ..PrimitiveUsageCounters::default()
        }
    }

    /// Clears `w0`, `y_port`, `k_port`, `w_sol`, and `lambda` for `n_ports` without allocating.
    pub fn clear(&mut self, n_ports: usize) {
        debug_assert!(n_ports <= MAX_SCHUR_PORTS);
        self.n_ports = n_ports.min(MAX_SCHUR_PORTS);
        for i in 0..self.n_ports {
            self.w0[i] = 0.0;
            self.w_sol[i] = 0.0;
            self.lambda[i] = 0.0;
            for j in 0..self.n_ports {
                self.y_port[i][j] = 0.0;
                self.k_port[i][j] = 0.0;
            }
        }
    }

    /// Adds a conservative skew-symmetric Dirac bond `alpha` between port `i` and port `j`:
    /// `K[i][j] += alpha`, `K[j][i] -= alpha` (exact zero net power).
    #[inline]
    pub fn add_skew_coupling(&mut self, i: usize, j: usize, alpha: f64) {
        self.k_port[i][j] += alpha;
        self.k_port[j][i] -= alpha;
    }

    /// Adds a passive diagonal impedance `z_diss >= 0` on port `i`: `K[i][i] -= z_diss`.
    #[inline]
    pub fn add_passive_impedance(&mut self, i: usize, z_diss: f64) {
        self.k_port[i][i] -= z_diss.max(0.0);
    }

    /// Returns instantaneous net port power `w_sol^T * lambda` (`<= 0` for passive `K`, `0` if skew).
    #[inline]
    pub fn net_port_power(&self) -> f64 {
        let mut p = 0.0_f64;
        for i in 0..self.n_ports {
            p += self.w_sol[i] * self.lambda[i];
        }
        p
    }
}

/// Power-preserving multi-domain Dirac interconnection primitives.
pub struct DiracJunction;

impl DiracJunction {
    /// Fast path (`P = 2`): exact 2-way orthogonal Cayley exchange between two subsystems
    /// with effective inverse inertias `(a, b)` and unconstrained flows `(f0, v0)`.
    ///
    /// Returns `(f_mid, v_mid)` satisfying `Delta H == 0` identically to machine precision.
    #[inline]
    pub fn cayley_2way(a: f64, b: f64, f0: f64, v0: f64, dt: f64) -> (f64, f64) {
        let det = 1.0 + 0.25 * dt * dt * a * b;
        let f_mid = (f0 - 0.5 * dt * a * v0) / det;
        let v_mid = (v0 + 0.5 * dt * b * f0) / det;
        (f_mid, v_mid)
    }

    /// Counted variant of [`Self::cayley_2way`] that records execution into `counters`.
    #[inline]
    pub fn cayley_2way_counted(
        counters: &mut PrimitiveUsageCounters,
        a: f64,
        b: f64,
        f0: f64,
        v0: f64,
        dt: f64,
    ) -> (f64, f64) {
        counters.dirac_junction_solves += 1;
        Self::cayley_2way(a, b, f0, v0, dt)
    }

    /// Exact orthogonal 2x2 Givens wave-port rotation between modal velocity `v` and FDN wave `w`.
    ///
    /// Preserves `v_next^2 + w_next^2 == v^2 + w^2` identically.
    #[inline]
    pub fn givens_2way(cos_phi: f64, sin_phi: f64, v: f64, w: f64) -> (f64, f64) {
        (cos_phi * v + sin_phi * w, cos_phi * w - sin_phi * v)
    }

    /// Simultaneous `P x P` singularity-free Woodbury / Schur-complement solve:
    /// `(I_P - (dt / 2) * Y_port * K) * w = w0`, `lambda = K * w`.
    ///
    /// Unconditionally nonsingular by Theorem 1 whenever `Y_port >= 0` and `K + K^T <= 0`.
    pub fn solve_schur_ports(ws: &mut SchurPortWorkspace, dt: f64) {
        ws.solves_executed += 1;
        let p = ws.n_ports.min(MAX_SCHUR_PORTS);
        if p == 0 {
            return;
        }
        let h = 0.5 * dt;
        let mut mat = [[0.0_f64; MAX_SCHUR_PORTS]; MAX_SCHUR_PORTS];
        let mut rhs = [0.0_f64; MAX_SCHUR_PORTS];
        for i in 0..p {
            rhs[i] = ws.w0[i];
            for j in 0..p {
                let mut yk = 0.0_f64;
                for m in 0..p {
                    yk += ws.y_port[i][m] * ws.k_port[m][j];
                }
                mat[i][j] = if i == j { 1.0 - h * yk } else { -h * yk };
            }
        }
        solve_dense_small(p, &mut mat, &mut rhs);
        ws.w_sol[..p].copy_from_slice(&rhs[..p]);
        for i in 0..p {
            let mut lam = 0.0_f64;
            for j in 0..p {
                lam += ws.k_port[i][j] * ws.w_sol[j];
            }
            ws.lambda[i] = lam;
        }
    }

    /// Exact rank-1 conservative pneumatic air-cavity spring step coupling top and optional back
    /// plate [`ModalBank`]s (with piston-area accesses) to a [`HelmholtzCavityPort`].
    ///
    /// Preserves the exact coupled Hamiltonian
    /// `H_top + H_back + p_h^2 / (2 M_H) + 0.5 * K_air * (q_h - V_plates)^2` to machine precision
    /// in lossless audit mode, and returns the monopole acoustic pressure contribution.
    pub fn step_pneumatic_cavity_port(
        cavity: &mut HelmholtzCavityPort,
        top_bank: &mut ModalBank,
        top_area_access: &ModalAccess,
        mut back_bank: Option<(&mut ModalBank, &ModalAccess)>,
        dt: f64,
    ) -> f64 {
        let h = 0.5 * dt;
        // 1. Capture pre-step plate volume displacement before updating modal state.
        let mut v_plates_n = top_bank.current_port_displacement(top_area_access);
        if let Some((ref back, back_acc)) = back_bank {
            v_plates_n += back.current_port_displacement(back_acc);
        }
        let p_cav_n = cavity.k_air * (cavity.q_h - v_plates_n);

        // 2. Predict unconstrained midpoint velocities and port mobilities.
        top_bank.predict_midpoint_simd(dt);
        let mut u_plates_0 = top_bank.gather_port_velocity(top_area_access);
        let mut y_plates = top_bank.port_mobility(top_area_access, top_area_access);
        if let Some((ref mut back, back_acc)) = back_bank {
            back.predict_midpoint_simd(dt);
            u_plates_0 += back.gather_port_velocity(back_acc);
            y_plates += back.port_mobility(back_acc, back_acc);
        }

        // 3. Unconstrained Helmholtz neck flow and exact closed-form midpoint cavity pressure.
        let r_eff = if cavity.lossless_audit {
            0.0
        } else {
            cavity.r_h
        };
        let d_h = 1.0 + h * (r_eff / cavity.mass_h);
        let y_h = 1.0 / (cavity.mass_h * d_h);
        let u_h_0 = cavity.p_h * y_h;

        let denom = 1.0 + h * h * cavity.k_air * (y_h + y_plates);
        let p_cav_mid = (p_cav_n + h * cavity.k_air * (u_h_0 - u_plates_0)) / denom;

        // 4. Scatter +p_cav_mid into plates and -p_cav_mid into Helmholtz neck.
        top_bank.scatter_and_reflect_simd(top_area_access, p_cav_mid, dt);
        if let Some((back, back_acc)) = back_bank {
            back.scatter_and_reflect_simd(back_acc, p_cav_mid, dt);
        }
        let u_h_mid = u_h_0 - h * y_h * p_cav_mid;
        cavity.p_h = 2.0 * cavity.mass_h * u_h_mid - cavity.p_h;
        cavity.q_h += dt * u_h_mid;
        cavity.steps_executed += 1;

        // Monopole radiation pressure proxy proportional to cavity pressure.
        p_cav_mid
    }
}

/// Gaussian elimination with partial pivoting on stack-resident `p x p` matrix (`p <= MAX_SCHUR_PORTS`).
fn solve_dense_small(
    p: usize,
    a: &mut [[f64; MAX_SCHUR_PORTS]; MAX_SCHUR_PORTS],
    b: &mut [f64; MAX_SCHUR_PORTS],
) {
    for col in 0..p {
        let mut piv = col;
        let mut piv_abs = a[col][col].abs();
        for (r, row) in a.iter().enumerate().take(p).skip(col + 1) {
            let v = row[col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv = r;
            }
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        if diag.abs() <= 1e-30 {
            continue;
        }
        let inv_diag = 1.0 / diag;
        for r in (col + 1)..p {
            let factor = a[r][col] * inv_diag;
            a[r][col] = 0.0;
            for c in (col + 1)..p {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }
    for i in (0..p).rev() {
        let mut sum = b[i];
        for c in (i + 1)..p {
            sum -= a[i][c] * b[c];
        }
        let diag = a[i][i];
        b[i] = if diag.abs() > 1e-30 { sum / diag } else { 0.0 };
    }
}
