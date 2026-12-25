//! Strang-split 1D nonlinear Euler/Webster-Burgers brass horn (`NonlinearEulerHorn1D`)
//! with `K_d = 5` passive viscothermal walls and 3 Harrison 4-port piston valves.

use crate::phs::waveguide::{
    C_AIR, DIFFUSIVE_FREQS_HZ, DIFFUSIVE_WEIGHTS, GAMMA_AIR, LevineSchwingerPort, NU_AIR, RHO_AIR,
    SQRT_PRANDTL, VISCOTHERMAL_POLES,
};
use crate::phs::{PassiveSubsystem, PrimitiveUsageCounters};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Harrison et al. (2015) power-preserving 4-port piston valve junction with continuous depression.
#[derive(Clone, Debug)]
pub struct PistonValveJunction {
    /// Main-bore cell index where the valve routes flow into the crook.
    pub main_cell: usize,
    /// Continuous valve depression in `[0.0 (bypass) .. 1.0 (full crook)]`.
    pub depression: f64,
    /// Valve crook density state (`kg / m^3`).
    pub crook_rho: Box<[f64]>,
    /// Valve crook momentum state (`kg / (m^2 * s)`).
    pub crook_mom: Box<[f64]>,
    crook_rho_next: Box<[f64]>,
    crook_mom_next: Box<[f64]>,
    crook_area: f64,
}

impl PistonValveJunction {
    /// Creates an idle piston valve junction at `main_cell` with `crook_cells` tubing cells.
    pub fn new(main_cell: usize, crook_cells: usize, crook_area: f64) -> Self {
        let len = crook_cells.max(4);
        Self {
            main_cell,
            depression: 0.0,
            crook_rho: vec![RHO_AIR; len].into_boxed_slice(),
            crook_mom: vec![0.0; len].into_boxed_slice(),
            crook_rho_next: vec![RHO_AIR; len].into_boxed_slice(),
            crook_mom_next: vec![0.0; len].into_boxed_slice(),
            crook_area: crook_area.max(1e-6),
        }
    }

    /// Resets valve crook air to ambient rest state.
    pub fn reset(&mut self) {
        self.crook_rho.fill(RHO_AIR);
        self.crook_mom.fill(0.0);
        self.crook_rho_next.fill(RHO_AIR);
        self.crook_mom_next.fill(0.0);
    }
}

/// Strang-split 1D nonlinear isentropic Euler/Webster-Burgers horn with `K_d = 5`
/// viscothermal walls, 3 Harrison 4-port piston valves, and flared bell radiation.
#[derive(Clone, Debug)]
pub struct NonlinearEulerHorn1D {
    /// Number of finite-volume cells along the main bore.
    pub n_cells: usize,
    /// Spatial cell spacing `dx` in meters.
    pub dx: f64,
    /// Cross-sectional area `S(x_i)` (`[n_cells]`).
    pub area: Box<[f64]>,
    /// Geometric flare derivative `dS / dx` (`[n_cells]`).
    pub d_area_dx: Box<[f64]>,
    /// Conserved mass density `rho_i` (`kg / m^3`, `[n_cells]`).
    pub rho: Box<[f64]>,
    /// Conserved axial momentum `m_i = rho_i * v_i` (`[n_cells]`).
    pub mom: Box<[f64]>,
    /// Pre-allocated MUSCL density update scratch (`[n_cells]`).
    pub rho_next: Box<[f64]>,
    /// Pre-allocated MUSCL momentum update scratch (`[n_cells]`).
    pub mom_next: Box<[f64]>,
    /// Thermal diffusive auxiliary states (`[n_cells][VISCOTHERMAL_POLES]`).
    pub psi_p: Box<[[f64; VISCOTHERMAL_POLES]]>,
    /// Viscous diffusive auxiliary states (`[n_cells][VISCOTHERMAL_POLES]`).
    pub psi_u: Box<[[f64; VISCOTHERMAL_POLES]]>,
    /// Three Harrison et al. (2015) 4-port piston valve crooks.
    pub valves: [PistonValveJunction; 3],
    /// Flared bell passive Levine-Schwinger radiation port.
    pub rad_bell: LevineSchwingerPort,
    /// Lossless audit flag (disables viscothermal and bell resistive dissipation).
    pub lossless_audit: bool,
    /// Step execution counter for Gate G9 primitive-path verification.
    pub steps_executed: u64,
    length_m: f64,
    omega_d: [f64; VISCOTHERMAL_POLES],
    visc_coeff: Box<[f64]>,
}

impl NonlinearEulerHorn1D {
    /// Creates a 1D nonlinear Euler-Webster horn from cell radius profile `radii_m`.
    pub fn new(
        length_m: f64,
        radii_m: &[f64],
        valves: [PistonValveJunction; 3],
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        if radii_m.len() < 8 || !length_m.is_finite() || length_m <= 0.0 {
            return Err("nonlinear horn requires >= 8 cells and positive finite length");
        }
        let n = radii_m.len();
        let dx = length_m / n as f64;
        let mut area = vec![0.0_f64; n].into_boxed_slice();
        for (i, &r) in radii_m.iter().enumerate() {
            let rr = r.max(5e-4);
            area[i] = PI * rr * rr;
        }
        let mut d_area_dx = vec![0.0_f64; n].into_boxed_slice();
        for i in 0..n {
            let left = if i > 0 { area[i - 1] } else { area[0] };
            let right = if i + 1 < n { area[i + 1] } else { area[n - 1] };
            let span = if i == 0 || i + 1 == n { dx } else { 2.0 * dx };
            d_area_dx[i] = (right - left) / span;
        }
        let mut omega_d = [0.0_f64; VISCOTHERMAL_POLES];
        for m in 0..VISCOTHERMAL_POLES {
            omega_d[m] = TAU * DIFFUSIVE_FREQS_HZ[m];
        }
        let mut horn = Self {
            n_cells: n,
            dx,
            area,
            d_area_dx,
            rho: vec![RHO_AIR; n].into_boxed_slice(),
            mom: vec![0.0; n].into_boxed_slice(),
            rho_next: vec![RHO_AIR; n].into_boxed_slice(),
            mom_next: vec![0.0; n].into_boxed_slice(),
            psi_p: vec![[0.0; VISCOTHERMAL_POLES]; n].into_boxed_slice(),
            psi_u: vec![[0.0; VISCOTHERMAL_POLES]; n].into_boxed_slice(),
            valves,
            rad_bell: LevineSchwingerPort::unflanged(radii_m[n - 1]),
            lossless_audit: false,
            steps_executed: 0,
            length_m,
            omega_d,
            visc_coeff: vec![0.0; n].into_boxed_slice(),
        };
        horn.prepare(sample_rate_hz)?;
        Ok(horn)
    }

    /// Isentropic acoustic pressure perturbation `p(rho) = p_atm * ((rho/rho_0)^gamma - 1)`.
    #[inline]
    pub fn isentropic_pressure(rho: f64) -> f64 {
        let p_atm = RHO_AIR * C_AIR * C_AIR / GAMMA_AIR;
        let ratio = (rho / RHO_AIR).clamp(0.25, 4.0);
        p_atm * (ratio.powf(GAMMA_AIR) - 1.0)
    }

    /// Local nonlinear sound speed `c(rho) = c_0 * (rho / rho_0)^((gamma - 1)/2)`.
    #[inline]
    pub fn local_sound_speed(rho: f64) -> f64 {
        let ratio = (rho / RHO_AIR).clamp(0.25, 4.0);
        C_AIR * ratio.powf(0.5 * (GAMMA_AIR - 1.0))
    }

    /// Returns Gate G9 runtime usage counters for this nonlinear horn.
    #[inline]
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        PrimitiveUsageCounters {
            waveguide_steps: self.steps_executed,
            ..PrimitiveUsageCounters::default()
        }
    }

    /// Advances one Strang-split step (half viscothermal -> full MUSCL Euler + valves -> half viscothermal).
    ///
    /// Returns `(mouthpiece_pressure_pa, bell_radiated_pressure_pa)`.
    pub fn step_horn(&mut self, u_in: f64, dt: f64) -> (f64, f64) {
        self.steps_executed += 1;
        if !self.lossless_audit {
            self.step_viscothermal_half(0.5 * dt);
        }
        self.step_muscl_main(u_in, dt);
        self.step_piston_valves(dt);
        if !self.lossless_audit {
            self.step_viscothermal_half(0.5 * dt);
        }
        let p_in = Self::isentropic_pressure(self.rho[0]);
        let p_bell = Self::isentropic_pressure(self.rho[self.n_cells - 1]);
        self.rad_bell.last_radiated_p = if self.lossless_audit { 0.0 } else { p_bell };
        (p_in, self.rad_bell.last_radiated_p)
    }

    fn step_viscothermal_half(&mut self, half_dt: f64) {
        let thermal_ratio = (GAMMA_AIR - 1.0) / SQRT_PRANDTL;
        let h = 0.5 * half_dt;
        for i in 0..self.n_cells {
            let cv = self.visc_coeff[i];
            let ct = cv * thermal_ratio;
            let rho_i = self.rho[i].max(0.1 * RHO_AIR);
            let v_old = self.mom[i] / rho_i;
            let drho_old = self.rho[i] - RHO_AIR;
            let (mut sum_a, mut sum_au, mut sum_ap) = (0.0_f64, 0.0_f64, 0.0_f64);
            for m in 0..VISCOTHERMAL_POLES {
                let a = (2.0 * DIFFUSIVE_WEIGHTS[m]) / (2.0 + half_dt * self.omega_d[m]);
                sum_a += a;
                sum_au += a * self.psi_u[i][m];
                sum_ap += a * self.psi_p[i][m];
            }
            let v_bar = (v_old + h * cv * sum_au) / (1.0 + h * cv * sum_a);
            let drho_bar = (drho_old + h * ct * sum_ap) / (1.0 + h * ct * sum_a);
            for m in 0..VISCOTHERMAL_POLES {
                let hw = half_dt * self.omega_d[m];
                let inv_d = 1.0 / (2.0 + hw);
                self.psi_u[i][m] = ((2.0 - hw) * self.psi_u[i][m] + 2.0 * hw * v_bar) * inv_d;
                self.psi_p[i][m] = ((2.0 - hw) * self.psi_p[i][m] + 2.0 * hw * drho_bar) * inv_d;
            }
            let v_new = (2.0 * v_bar - v_old).clamp(-0.5 * C_AIR, 0.5 * C_AIR);
            let rho_new =
                (RHO_AIR + (2.0 * drho_bar - drho_old)).clamp(0.4 * RHO_AIR, 2.5 * RHO_AIR);
            self.rho[i] = rho_new;
            self.mom[i] = rho_new * v_new;
        }
    }

    fn step_muscl_main(&mut self, u_in: f64, dt: f64) {
        let n = self.n_cells;
        let inv_dx = 1.0 / self.dx;
        let v_in = (u_in / self.area[0]).clamp(-0.4 * C_AIR, 0.4 * C_AIR);
        let mut f_rho_prev = self.rho[0] * v_in;
        let mut f_mom_prev = self.rho[0] * v_in * v_in + Self::isentropic_pressure(self.rho[0]);
        let mut s_prev = self.area[0];

        for i in 0..n {
            let (f_rho_r, f_mom_r, s_r) = if i + 1 < n {
                let (rl, ml, rr, mr) = muscl_interface(&self.rho, &self.mom, i);
                let (fr, fm) = rusanov_flux(rl, ml, rr, mr);
                (fr, fm, 0.5 * (self.area[i] + self.area[i + 1]))
            } else {
                let p_end = Self::isentropic_pressure(self.rho[n - 1]);
                self.rad_bell.v_prev = self.rad_bell.v_state;
                self.rad_bell.v_state += (dt / self.rad_bell.l_rad) * p_end;
                let (fr, fm) = if self.lossless_audit {
                    // Reflective lossless wall at bell end during audit.
                    rusanov_flux(
                        self.rho[n - 1],
                        self.mom[n - 1],
                        self.rho[n - 1],
                        -self.mom[n - 1],
                    )
                } else {
                    // Passive characteristic outflow into ambient atmosphere (RHO_AIR, 0).
                    rusanov_flux(self.rho[n - 1], self.mom[n - 1], RHO_AIR, 0.0)
                };
                (fr, fm, self.area[n - 1])
            };
            let inv_s = 1.0 / self.area[i];
            let p_i = Self::isentropic_pressure(self.rho[i]);
            let rho_new = self.rho[i] - dt * inv_dx * inv_s * (s_r * f_rho_r - s_prev * f_rho_prev);
            let mom_new = self.mom[i] - dt * inv_dx * inv_s * (s_r * f_mom_r - s_prev * f_mom_prev)
                + dt * p_i * inv_s * (s_r - s_prev) * inv_dx;
            self.rho_next[i] = rho_new.clamp(0.4 * RHO_AIR, 2.5 * RHO_AIR);
            self.mom_next[i] = mom_new.clamp(-0.6 * RHO_AIR * C_AIR, 0.6 * RHO_AIR * C_AIR);
            f_rho_prev = f_rho_r;
            f_mom_prev = f_mom_r;
            s_prev = s_r;
        }
        self.rho.copy_from_slice(&self.rho_next);
        self.mom.copy_from_slice(&self.mom_next);
    }

    fn step_piston_valves(&mut self, dt: f64) {
        let inv_dx = 1.0 / self.dx;
        for v_idx in 0..3 {
            let cell = self.valves[v_idx].main_cell;
            let dep = self.valves[v_idx].depression.clamp(0.0, 1.0);
            if cell == 0 || cell + 2 >= self.n_cells || dep <= 1e-6 {
                continue;
            }
            // Exact orthogonal 2x2 Givens port mixing at crook entrance & exit preserves perturbation energy.
            let (s_val, c_val) = (dep * FRAC_PI_2 * 0.5).sin_cos();
            let v = &mut self.valves[v_idx];
            let m_len = v.crook_rho.len();
            let (dr0, dm0) = (self.rho[cell] - RHO_AIR, self.mom[cell]);
            let (cr0, cm0) = (v.crook_rho[0] - RHO_AIR, v.crook_mom[0]);
            let (dr0_n, cr0_n) = crate::phs::DiracJunction::givens_2way(c_val, s_val, dr0, cr0);
            let (dm0_n, cm0_n) = crate::phs::DiracJunction::givens_2way(c_val, s_val, dm0, cm0);
            self.rho[cell] = (RHO_AIR + dr0_n).clamp(0.4 * RHO_AIR, 2.5 * RHO_AIR);
            self.mom[cell] = dm0_n;
            v.crook_rho[0] = (RHO_AIR + cr0_n).clamp(0.4 * RHO_AIR, 2.5 * RHO_AIR);
            v.crook_mom[0] = cm0_n;

            let (dr1, dm1) = (self.rho[cell + 1] - RHO_AIR, self.mom[cell + 1]);
            let (cr1, cm1) = (v.crook_rho[m_len - 1] - RHO_AIR, v.crook_mom[m_len - 1]);
            let (dr1_n, cr1_n) = crate::phs::DiracJunction::givens_2way(c_val, s_val, dr1, cr1);
            let (dm1_n, cm1_n) = crate::phs::DiracJunction::givens_2way(c_val, s_val, dm1, cm1);
            self.rho[cell + 1] = (RHO_AIR + dr1_n).clamp(0.4 * RHO_AIR, 2.5 * RHO_AIR);
            self.mom[cell + 1] = dm1_n;
            v.crook_rho[m_len - 1] = (RHO_AIR + cr1_n).clamp(0.4 * RHO_AIR, 2.5 * RHO_AIR);
            v.crook_mom[m_len - 1] = cm1_n;

            advance_crook_muscl(v, dt, inv_dx);
        }
    }
}

impl PassiveSubsystem for NonlinearEulerHorn1D {
    fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        let dt = 1.0 / sample_rate_hz;
        self.dx = (self.length_m / self.n_cells as f64).max(1.5 * C_AIR * dt);
        for i in 0..self.n_cells {
            let r = (self.area[i] / PI).sqrt();
            self.visc_coeff[i] = (2.0 * NU_AIR.sqrt() / r.max(5e-4)).min(12.0);
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.rho.fill(RHO_AIR);
        self.mom.fill(0.0);
        self.rho_next.fill(RHO_AIR);
        self.mom_next.fill(0.0);
        self.psi_p.fill([0.0; VISCOTHERMAL_POLES]);
        self.psi_u.fill([0.0; VISCOTHERMAL_POLES]);
        for v in &mut self.valves {
            v.reset();
        }
        self.rad_bell.reset();
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
    }

    fn hamiltonian_energy_j(&self) -> f64 {
        let mut e = 0.0_f64;
        for i in 0..self.n_cells {
            let vol = self.dx * self.area[i];
            let drho = self.rho[i] - RHO_AIR;
            let kin = 0.5 * self.mom[i] * self.mom[i] / self.rho[i].max(0.1 * RHO_AIR);
            let pot = 0.5 * C_AIR * C_AIR * drho * drho / RHO_AIR;
            e += vol * (kin + pot);
        }
        for v in &self.valves {
            for j in 0..v.crook_rho.len() {
                let vol = self.dx * v.crook_area;
                let drho = v.crook_rho[j] - RHO_AIR;
                let kin = 0.5 * v.crook_mom[j] * v.crook_mom[j] / v.crook_rho[j].max(0.1 * RHO_AIR);
                let pot = 0.5 * C_AIR * C_AIR * drho * drho / RHO_AIR;
                e += vol * (kin + pot);
            }
        }
        e
    }
}

fn advance_crook_muscl(v: &mut PistonValveJunction, dt: f64, inv_dx: f64) {
    let m_len = v.crook_rho.len();
    for j in 0..m_len {
        let (fl_r, fl_m) = if j == 0 {
            rusanov_flux(
                v.crook_rho[0],
                -v.crook_mom[0],
                v.crook_rho[0],
                v.crook_mom[0],
            )
        } else {
            let (rl, ml, rr, mr) = muscl_interface(&v.crook_rho, &v.crook_mom, j - 1);
            rusanov_flux(rl, ml, rr, mr)
        };
        let (fr_r, fr_m) = if j + 1 < m_len {
            let (rl, ml, rr, mr) = muscl_interface(&v.crook_rho, &v.crook_mom, j);
            rusanov_flux(rl, ml, rr, mr)
        } else {
            rusanov_flux(
                v.crook_rho[m_len - 1],
                v.crook_mom[m_len - 1],
                v.crook_rho[m_len - 1],
                -v.crook_mom[m_len - 1],
            )
        };
        v.crook_rho_next[j] =
            (v.crook_rho[j] - dt * inv_dx * (fr_r - fl_r)).clamp(0.4 * RHO_AIR, 2.5 * RHO_AIR);
        v.crook_mom_next[j] = (v.crook_mom[j] - dt * inv_dx * (fr_m - fl_m))
            .clamp(-0.6 * RHO_AIR * C_AIR, 0.6 * RHO_AIR * C_AIR);
    }
    v.crook_rho.copy_from_slice(&v.crook_rho_next);
    v.crook_mom.copy_from_slice(&v.crook_mom_next);
}

#[inline]
fn minmod(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        0.0
    } else if a.abs() < b.abs() {
        a
    } else {
        b
    }
}

#[inline]
fn muscl_interface(rho: &[f64], mom: &[f64], i: usize) -> (f64, f64, f64, f64) {
    let n = rho.len();
    let i_m1 = i.saturating_sub(1);
    let i_p1 = (i + 1).min(n - 1);
    let i_p2 = (i + 2).min(n - 1);
    let sr_l = minmod(rho[i] - rho[i_m1], rho[i_p1] - rho[i]);
    let sm_l = minmod(mom[i] - mom[i_m1], mom[i_p1] - mom[i]);
    let sr_r = minmod(rho[i_p1] - rho[i], rho[i_p2] - rho[i_p1]);
    let sm_r = minmod(mom[i_p1] - mom[i], mom[i_p2] - mom[i_p1]);
    (
        (rho[i] + 0.5 * sr_l).clamp(0.4 * RHO_AIR, 2.5 * RHO_AIR),
        mom[i] + 0.5 * sm_l,
        (rho[i_p1] - 0.5 * sr_r).clamp(0.4 * RHO_AIR, 2.5 * RHO_AIR),
        mom[i_p1] - 0.5 * sm_r,
    )
}

#[inline]
fn rusanov_flux(rl: f64, ml: f64, rr: f64, mr: f64) -> (f64, f64) {
    let vl = ml / rl;
    let vr = mr / rr;
    let pl = NonlinearEulerHorn1D::isentropic_pressure(rl);
    let pr = NonlinearEulerHorn1D::isentropic_pressure(rr);
    let smax = (vl.abs() + NonlinearEulerHorn1D::local_sound_speed(rl))
        .max(vr.abs() + NonlinearEulerHorn1D::local_sound_speed(rr));
    let f_rho = 0.5 * (ml + mr) - 0.5 * smax * (rr - rl);
    let f_mom = 0.5 * (ml * vl + pl + mr * vr + pr) - 0.5 * smax * (mr - ml);
    (f_rho, f_mom)
}
