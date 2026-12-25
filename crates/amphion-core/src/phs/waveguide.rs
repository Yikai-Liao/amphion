//! 1D passive acoustic wave propagation: staggered lossy viscothermal bores (`LossyBore1D`),
//! Lefebvre-Scavone toneholes, Levine-Schwinger open-end radiation, and unified [`Waveguide1D`].
//!
//! Nonlinear brass horns live in [`crate::phs::euler_horn`] and are re-exported here.

use crate::phs::{HelmholtzCavityPort, PassiveSubsystem, PrimitiveUsageCounters, UnitaryFdnBank};
use std::f64::consts::{PI, TAU};

pub use crate::phs::euler_horn::{NonlinearEulerHorn1D, PistonValveJunction};

/// Air density at 20 C (`kg / m^3`).
pub const RHO_AIR: f64 = 1.204;
/// Speed of sound in air at 20 C (`m / s`).
pub const C_AIR: f64 = 343.2;
/// Ratio of specific heats of dry air (`gamma`).
pub const GAMMA_AIR: f64 = 1.4;
/// Kinematic viscosity of air (`m^2 / s`).
pub const NU_AIR: f64 = 1.516e-5;
/// Square root of Prandtl number in air.
pub const SQRT_PRANDTL: f64 = 0.841;

/// Number of passive diffusive auxiliary poles matching fractional `sqrt(s)` viscothermal
/// boundary layers across 50 Hz .. 10 kHz (Thibault & Chabassier 2021).
pub const VISCOTHERMAL_POLES: usize = 5;

/// Optimal 5-pole Thibault & Chabassier (2021) diffusive poles `f_m` (Hz) matching Zwikker-Kosten
/// across 50 Hz .. 10 kHz within `< 0.27 cents` phase speed and `< 2.1%` attenuation error.
pub(crate) const DIFFUSIVE_FREQS_HZ: [f64; VISCOTHERMAL_POLES] = [
    14.777_612,
    139.529_904,
    707.119_798,
    3_583.573_077,
    33_835.833_462,
];
/// Positive quadrature weights `mu_m > 0` (`s^{-1/2}`) paired with [`DIFFUSIVE_FREQS_HZ`].
pub(crate) const DIFFUSIVE_WEIGHTS: [f64; VISCOTHERMAL_POLES] =
    [11.734_193, 15.891_462, 33.970_307, 80.535_233, 561.486_968];

/// Passive 1D acoustic wave propagation medium, cavity, or unitary FDN network.
#[derive(Clone, Debug)]
pub enum Waveguide1D {
    /// Staggered 1D variable-area viscothermal acoustic bore (woodwinds, marimba tube).
    LossyBore(LossyBore1D),
    /// Strang-split 1D lossy nonlinear Euler/Webster-Burgers horn (brass).
    NonlinearEulerHorn(Box<NonlinearEulerHorn1D>),
    /// Unitary orthogonal Feedback Delay Network (`Fwht64`, `Fwht16`, `GivensDiffGfdn8`).
    UnitaryFdn(UnitaryFdnBank),
    /// Lumped Helmholtz soundhole/cavity oscillator.
    HelmholtzPort(HelmholtzCavityPort),
}

/// Passive Levine-Schwinger RL open-end or flared-bell radiation port (Silva et al. 2009).
#[derive(Clone, Copy, Debug)]
pub struct LevineSchwingerPort {
    /// Parallel radiation resistance `R_rad > 0` (`Pa * s / m^3`).
    pub r_rad: f64,
    /// Parallel radiation inertance `L_rad > 0` (`kg / m^4`).
    pub l_rad: f64,
    /// Current inductive volume-velocity state `v^{n+1/2}`.
    pub v_state: f64,
    /// Previous-step inductive state `v^{n-1/2}` for exact staggered bilinear energy.
    pub v_prev: f64,
    /// Most recent radiated acoustic pressure sample (`Pa`).
    pub last_radiated_p: f64,
}

impl LevineSchwingerPort {
    /// Builds an unflanged open-end Levine-Schwinger RL network for pipe exit radius `radius_m`.
    pub fn unflanged(radius_m: f64) -> Self {
        let r = radius_m.max(1e-4);
        let area = PI * r * r;
        let z0 = RHO_AIR * C_AIR / area;
        Self {
            r_rad: 1.15 * z0,
            l_rad: RHO_AIR * (0.6133 * r) / area,
            v_state: 0.0,
            v_prev: 0.0,
            last_radiated_p: 0.0,
        }
    }

    /// Resets inductive flow state to zero.
    pub fn reset(&mut self) {
        (self.v_state, self.v_prev, self.last_radiated_p) = (0.0, 0.0, 0.0);
    }

    /// Exact staggered inductive energy `0.5 * L_rad * v^{n+1/2} * v^{n-1/2}`.
    #[inline]
    pub fn staggered_energy_j(&self) -> f64 {
        0.5 * self.l_rad * self.v_state * self.v_prev
    }
}

/// Lefebvre-Scavone (2012) switching tonehole branch attached to bore cell `cell_idx`.
#[derive(Clone, Copy, Debug)]
pub struct ToneholeNode {
    /// Interior pressure node index `1 <= cell_idx < n_cells`.
    pub cell_idx: usize,
    /// Smooth pad opening in `[0.0 (closed) .. 1.0 (open)]` (zero switching impulse).
    pub pad_open: f64,
    /// Tonehole radius in meters.
    pub radius_m: f64,
    /// Chimney height in meters.
    pub chimney_m: f64,
    /// Shunt chimney volume velocity state `u_s^{n+1/2}`.
    pub shunt_u: f64,
    /// Previous-step shunt volume velocity `u_s^{n-1/2}` for exact staggered energy.
    pub shunt_u_prev: f64,
    /// Closed-pad cavity pressure state `p_cav^n`.
    pub cavity_p: f64,
    /// Open-hole radiation inductive flow state.
    pub rad_v: f64,
}

impl ToneholeNode {
    /// Creates a quiet tonehole node at `cell_idx`.
    pub fn new(cell_idx: usize, radius_m: f64, chimney_m: f64, pad_open: f64) -> Self {
        Self {
            cell_idx,
            pad_open: pad_open.clamp(0.0, 1.0),
            radius_m: radius_m.max(5e-4),
            chimney_m: chimney_m.max(1e-3),
            shunt_u: 0.0,
            shunt_u_prev: 0.0,
            cavity_p: 0.0,
            rad_v: 0.0,
        }
    }

    /// Effective passive `(inertance L_eff, cavity compliance C_cav, open radiation R_rad)`.
    #[inline]
    pub fn effective_params(&self, dt: f64, bore_cell_compliance: f64) -> (f64, f64, f64) {
        let area = PI * self.radius_m * self.radius_m;
        let theta = self.pad_open.clamp(0.0, 1.0);
        let l_chimney = RHO_AIR * (self.chimney_m + 0.82 * self.radius_m * theta) / area;
        let l_min = (2.5 * dt * dt) / bore_cell_compliance.max(1e-18);
        let l_eff = l_chimney.max(l_min);
        let c_phys = area * (self.chimney_m + 0.35 * self.radius_m) / (RHO_AIR * C_AIR * C_AIR);
        let c_min = (2.5 * dt * dt) / l_eff;
        let c_cav = c_phys.max(c_min);
        let r_rad = theta * 1.15 * (RHO_AIR * C_AIR / area);
        (l_eff, c_cav, r_rad)
    }

    /// Clears dynamic tonehole states.
    pub fn reset(&mut self) {
        (self.shunt_u, self.shunt_u_prev, self.cavity_p, self.rad_v) = (0.0, 0.0, 0.0, 0.0);
    }
}

/// Staggered 1D viscothermal acoustic tube with tonehole lattice & Levine-Schwinger radiation.
#[derive(Clone, Debug)]
pub struct LossyBore1D {
    /// Number of staggered velocity segments (`n_cells + 1` pressure nodes).
    pub n_cells: usize,
    /// Spatial step `dx` in meters (strictly enforces CFL `c * dt / dx < 1`).
    pub dx: f64,
    /// Cross-sectional area `S(x_l)` at pressure nodes (`[n_cells + 1]`).
    pub area_p: Box<[f64]>,
    /// Cross-sectional area `S(x_{l+1/2})` at velocity nodes (`[n_cells]`).
    pub area_u: Box<[f64]>,
    /// Acoustic pressure `p_l^n` (`Pa`, `[n_cells + 1]`).
    pub p: Box<[f64]>,
    /// Acoustic volume velocity `u_{l+1/2}^{n+1/2}` (`m^3 / s`, `[n_cells]`).
    pub u: Box<[f64]>,
    /// Previous-step volume velocity `u_{l+1/2}^{n-1/2}` for exact staggered Hamiltonian.
    pub u_prev: Box<[f64]>,
    /// Thermal diffusive auxiliary states (`[n_cells + 1][VISCOTHERMAL_POLES]`).
    pub psi_p: Box<[[f64; VISCOTHERMAL_POLES]]>,
    /// Viscous diffusive auxiliary states (`[n_cells][VISCOTHERMAL_POLES]`).
    pub psi_u: Box<[[f64; VISCOTHERMAL_POLES]]>,
    /// Diffusive pole frequencies `omega_m > 0` (`rad / s`).
    pub omega_d: [f64; VISCOTHERMAL_POLES],
    /// Symmetric thermal coupling weights `beta_p`.
    pub beta_p: Box<[[f64; VISCOTHERMAL_POLES]]>,
    /// Symmetric viscous coupling weights `beta_u`.
    pub beta_u: Box<[[f64; VISCOTHERMAL_POLES]]>,
    /// Switching tonehole lattice along the bore.
    pub toneholes: Box<[ToneholeNode]>,
    /// Passive Levine-Schwinger open-end radiation port.
    pub rad_end: LevineSchwingerPort,
    /// Lossless Hamiltonian audit flag (disables viscothermal & radiation resistance).
    pub lossless_audit: bool,
    /// Step execution counter for Gate G9 primitive-path verification.
    pub steps_executed: u64,
    length_m: f64,
    dt_prepared: f64,
}

impl LossyBore1D {
    /// Constructs a 1D variable-area bore from radius profile `radii_m` (length `n_cells + 1`).
    pub fn new(
        length_m: f64,
        radii_m: &[f64],
        toneholes: Vec<ToneholeNode>,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        if radii_m.len() < 4 || !length_m.is_finite() || length_m <= 0.0 {
            return Err("bore requires >= 4 radius nodes and positive finite length");
        }
        let n_cells = radii_m.len() - 1;
        let dx = length_m / n_cells as f64;
        let area_p: Box<[f64]> = radii_m.iter().map(|&r| PI * r.max(5e-4).powi(2)).collect();
        let area_u: Box<[f64]> = (0..n_cells)
            .map(|i| 0.5 * (area_p[i] + area_p[i + 1]))
            .collect();
        let omega_d = DIFFUSIVE_FREQS_HZ.map(|f| TAU * f);
        let mut bore = Self {
            n_cells,
            dx,
            area_p,
            area_u,
            p: vec![0.0; n_cells + 1].into_boxed_slice(),
            u: vec![0.0; n_cells].into_boxed_slice(),
            u_prev: vec![0.0; n_cells].into_boxed_slice(),
            psi_p: vec![[0.0; VISCOTHERMAL_POLES]; n_cells + 1].into_boxed_slice(),
            psi_u: vec![[0.0; VISCOTHERMAL_POLES]; n_cells].into_boxed_slice(),
            omega_d,
            beta_p: vec![[0.0; VISCOTHERMAL_POLES]; n_cells + 1].into_boxed_slice(),
            beta_u: vec![[0.0; VISCOTHERMAL_POLES]; n_cells].into_boxed_slice(),
            toneholes: toneholes.into_boxed_slice(),
            rad_end: LevineSchwingerPort::unflanged(radii_m[n_cells]),
            lossless_audit: false,
            steps_executed: 0,
            length_m,
            dt_prepared: 1.0 / sample_rate_hz.max(1.0),
        };
        bore.prepare(sample_rate_hz)?;
        Ok(bore)
    }

    /// Characteristic acoustic impedance `Z_0 = rho_0 * c_0 / S(0)` at the bore entrance.
    #[inline]
    pub fn entrance_impedance(&self) -> f64 {
        RHO_AIR * C_AIR / self.area_p[0]
    }

    /// Evaluates the 5-pole diffusive approximation `sum_m mu_m * (j*w)/(j*w + w_m)` to `sqrt(j*w)`.
    #[inline]
    pub fn diffusive_sqrt_jw(omega: f64) -> (f64, f64) {
        let (mut re, mut im) = (0.0_f64, 0.0_f64);
        let w2 = omega * omega;
        for m in 0..VISCOTHERMAL_POLES {
            let wm = TAU * DIFFUSIVE_FREQS_HZ[m];
            let inv = DIFFUSIVE_WEIGHTS[m] / (w2 + wm * wm);
            re += w2 * inv;
            im += omega * wm * inv;
        }
        (re, im)
    }

    /// Returns implicit entrance diagonal `a_0` and unconstrained next pressure `p0_free` for `u_f`.
    ///
    /// Allows reed and lip valves to eliminate entrance pumping flow implicitly in closed form.
    #[inline]
    pub fn entrance_implicit_params(&self, u_f: f64, dt: f64) -> (f64, f64) {
        let c0 = self.cell_compliance(0);
        let (diag_add, rhs_psi) = if self.lossless_audit {
            (0.0, 0.0)
        } else {
            diffusive_diagonal(&self.beta_p[0], &self.omega_d, &self.psi_p[0], dt)
        };
        let a0 = c0 / dt + diag_add;
        let p0_free = ((c0 / dt - diag_add) * self.p[0] + (u_f - self.u[0]) + rhs_psi) / a0;
        (a0, p0_free)
    }

    /// Returns Gate G9 runtime usage counters for this bore waveguide.
    #[inline]
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        PrimitiveUsageCounters {
            waveguide_steps: self.steps_executed,
            ..PrimitiveUsageCounters::default()
        }
    }

    /// Cell acoustic compliance `c_l = h_l * S_l / (rho_0 * c^2)` at pressure node `idx`.
    #[inline]
    pub fn cell_compliance(&self, idx: usize) -> f64 {
        let h_eff = if idx == 0 || idx == self.n_cells {
            0.5 * self.dx
        } else {
            self.dx
        };
        h_eff * self.area_p[idx] / (RHO_AIR * C_AIR * C_AIR)
    }

    /// Link acoustic inertance `l_j = dx * rho_0 / S_{j+1/2}` at velocity node `idx`.
    #[inline]
    pub fn link_inertance(&self, idx: usize) -> f64 {
        self.dx * RHO_AIR / self.area_u[idx]
    }

    /// Advances one staggered FDTD step driven by entrance volume velocity `u_in` (`m^3/s`).
    ///
    /// Returns `(entrance_pressure_pa, radiated_pressure_pa)`.
    pub fn step_port(&mut self, u_in: f64, dt: f64) -> (f64, f64) {
        self.steps_executed += 1;
        self.dt_prepared = dt;
        self.u_prev.copy_from_slice(&self.u);
        self.rad_end.v_prev = self.rad_end.v_state;
        for th in self.toneholes.iter_mut() {
            th.shunt_u_prev = th.shunt_u;
        }
        self.step_pressures_and_tonehole_cavities(u_in, dt);
        self.step_velocities_and_boundaries(dt);
        let p_rad = if self.lossless_audit {
            0.0
        } else {
            self.p[self.n_cells]
        };
        self.rad_end.last_radiated_p = p_rad;
        (self.p[0], p_rad)
    }

    fn step_pressures_and_tonehole_cavities(&mut self, u_in: f64, dt: f64) {
        let n = self.n_cells;
        for l in 0..=n {
            let c_l = self.cell_compliance(l);
            let mut flux = if l == 0 {
                u_in - self.u[0]
            } else if l == n {
                self.u[n - 1] - self.rad_end.v_state
            } else {
                self.u[l - 1] - self.u[l]
            };
            for th in self.toneholes.iter() {
                if th.cell_idx == l {
                    flux -= th.shunt_u;
                }
            }
            let p_old = self.p[l];
            let (mut diag_add, rhs_psi) = if self.lossless_audit {
                (0.0, 0.0)
            } else {
                diffusive_diagonal(&self.beta_p[l], &self.omega_d, &self.psi_p[l], dt)
            };
            if l == n && !self.lossless_audit {
                diag_add += 0.5 / self.rad_end.r_rad;
            }
            let p_new = ((c_l / dt - diag_add) * p_old + flux + rhs_psi) / (c_l / dt + diag_add);
            self.p[l] = p_new;
            if !self.lossless_audit {
                advance_diffusive_states(&mut self.psi_p[l], &self.omega_d, p_new + p_old, dt);
            }
        }
        for i in 0..self.toneholes.len() {
            let cell = self.toneholes[i].cell_idx;
            if cell > 0 && cell < n {
                let c_cell = self.cell_compliance(cell);
                let (_, c_cav, _) = self.toneholes[i].effective_params(dt, c_cell);
                let closed = 1.0 - self.toneholes[i].pad_open.clamp(0.0, 1.0);
                self.toneholes[i].cavity_p += (dt / c_cav) * closed * self.toneholes[i].shunt_u;
            }
        }
    }

    fn step_velocities_and_boundaries(&mut self, dt: f64) {
        let n = self.n_cells;
        for j in 0..n {
            let l_j = self.link_inertance(j);
            let dp = self.p[j] - self.p[j + 1];
            let u_old = self.u[j];
            let (diag_add, rhs_psi) = if self.lossless_audit {
                (0.0, 0.0)
            } else {
                diffusive_diagonal(&self.beta_u[j], &self.omega_d, &self.psi_u[j], dt)
            };
            let u_new = ((l_j / dt - diag_add) * u_old + dp + rhs_psi) / (l_j / dt + diag_add);
            self.u[j] = u_new;
            if !self.lossless_audit {
                advance_diffusive_states(&mut self.psi_u[j], &self.omega_d, u_new + u_old, dt);
            }
        }
        self.rad_end.v_state += (dt / self.rad_end.l_rad) * self.p[n];
        for i in 0..self.toneholes.len() {
            let cell = self.toneholes[i].cell_idx;
            if cell > 0 && cell < n {
                let c_cell = self.cell_compliance(cell);
                let (l_eff, _, r_rad) = self.toneholes[i].effective_params(dt, c_cell);
                let closed = 1.0 - self.toneholes[i].pad_open.clamp(0.0, 1.0);
                let p_drive = self.p[cell] - closed * self.toneholes[i].cavity_p;
                let r_eff = if self.lossless_audit { 0.0 } else { r_rad };
                let u_old = self.toneholes[i].shunt_u;
                self.toneholes[i].shunt_u =
                    ((l_eff / dt - 0.5 * r_eff) * u_old + p_drive) / (l_eff / dt + 0.5 * r_eff);
            }
        }
    }

    fn rebuild_viscothermal_weights(&mut self) {
        let th_const = ((GAMMA_AIR - 1.0) / SQRT_PRANDTL) * NU_AIR.sqrt();
        let vis_const = NU_AIR.sqrt();
        for l in 0..=self.n_cells {
            let h_eff = if l == 0 || l == self.n_cells {
                0.5 * self.dx
            } else {
                self.dx
            };
            let r = (self.area_p[l] / PI).sqrt();
            let kt = h_eff * (2.0 * self.area_p[l] / (r * RHO_AIR * C_AIR * C_AIR)) * th_const;
            for m in 0..VISCOTHERMAL_POLES {
                self.beta_p[l][m] = kt * DIFFUSIVE_WEIGHTS[m];
            }
        }
        for j in 0..self.n_cells {
            let r = (self.area_u[j] / PI).sqrt();
            let kv = self.dx * (2.0 * RHO_AIR / (r * self.area_u[j])) * vis_const;
            for m in 0..VISCOTHERMAL_POLES {
                self.beta_u[j][m] = kv * DIFFUSIVE_WEIGHTS[m];
            }
        }
    }
}

impl PassiveSubsystem for LossyBore1D {
    fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        let dt = 1.0 / sample_rate_hz;
        self.dt_prepared = dt;
        self.dx = (self.length_m / self.n_cells as f64).max(1.08 * C_AIR * dt);
        self.rebuild_viscothermal_weights();
        Ok(())
    }

    fn reset(&mut self) {
        self.p.fill(0.0);
        self.u.fill(0.0);
        self.u_prev.fill(0.0);
        self.psi_p.fill([0.0; VISCOTHERMAL_POLES]);
        self.psi_u.fill([0.0; VISCOTHERMAL_POLES]);
        for th in self.toneholes.iter_mut() {
            th.reset();
        }
        self.rad_end.reset();
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
    }

    fn hamiltonian_energy_j(&self) -> f64 {
        let mut e = 0.0_f64;
        for l in 0..=self.n_cells {
            e += 0.5 * self.cell_compliance(l) * self.p[l] * self.p[l];
        }
        for j in 0..self.n_cells {
            e += 0.5 * self.link_inertance(j) * self.u[j] * self.u_prev[j];
        }
        e += self.rad_end.staggered_energy_j();
        for th in self.toneholes.iter() {
            if th.cell_idx > 0 && th.cell_idx < self.n_cells {
                let c_cell = self.cell_compliance(th.cell_idx);
                let (l_eff, c_cav, _) = th.effective_params(self.dt_prepared, c_cell);
                e += 0.5 * c_cav * th.cavity_p * th.cavity_p;
                e += 0.5 * l_eff * th.shunt_u * th.shunt_u_prev;
            }
        }
        if !self.lossless_audit {
            e += diffusive_energy(&self.beta_p, &self.psi_p, &self.omega_d);
            e += diffusive_energy(&self.beta_u, &self.psi_u, &self.omega_d);
        }
        e
    }
}

/// Five-pole viscothermal diffusive array per staggered bore node.
type PoleRow = [f64; VISCOTHERMAL_POLES];

#[inline]
fn diffusive_energy(beta: &[PoleRow], psi: &[PoleRow], omega: &PoleRow) -> f64 {
    beta.iter().zip(psi).fold(0.0, |acc, (b, p)| {
        acc + (0..VISCOTHERMAL_POLES)
            .map(|m| 0.5 * (b[m] / omega[m]) * p[m] * p[m])
            .sum::<f64>()
    })
}

#[inline]
fn diffusive_diagonal(beta: &PoleRow, omega: &PoleRow, psi: &PoleRow, dt: f64) -> (f64, f64) {
    let (mut diag, mut rhs) = (0.0_f64, 0.0_f64);
    for m in 0..VISCOTHERMAL_POLES {
        let g = beta[m] / (1.0 + 0.5 * dt * omega[m]);
        diag += 0.5 * g;
        rhs += g * psi[m];
    }
    (diag, rhs)
}

#[inline]
fn advance_diffusive_states(psi: &mut PoleRow, omega: &PoleRow, x_sum: f64, dt: f64) {
    for m in 0..VISCOTHERMAL_POLES {
        let hw = 0.5 * dt * omega[m];
        psi[m] = ((1.0 - hw) * psi[m] + hw * x_sum) / (1.0 + hw);
    }
}
