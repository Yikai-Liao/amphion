//! Brass 2-DOF outward/transverse lip valve (Adachi & Sato 1996) with SAV lip closure
//! and implicit bore-entrance coupling.

use crate::phs::exciter::aero_valve::{AeroStepResult, ReedValve};
use crate::phs::waveguide::{LossyBore1D, NonlinearEulerHorn1D, RHO_AIR};

/// Brass 2-DOF outward/transverse lip valve (Adachi & Sato 1996) with SAV closure.
#[derive(Clone, Debug)]
pub struct LipValve2Dof {
    /// Transverse lip opening `y_perp` (`m`, `> 0` open).
    pub y_perp: f64,
    /// Transverse lip velocity `v_perp` (`m / s`).
    pub v_perp: f64,
    /// Axial outward swinging-door displacement `y_par` (`m`).
    pub y_par: f64,
    /// Axial swinging-door velocity `v_par` (`m / s`).
    pub v_par: f64,
    /// Equilibrium transverse opening `y0_perp` (`m`).
    pub y0_perp: f64,
    /// Equilibrium axial position `y0_par` (`m`).
    pub y0_par: f64,
    /// Effective lip mass `m_L` (`kg`).
    pub mass_kg: f64,
    /// Transverse lip stiffness `k_perp` (`N / m`).
    pub k_perp: f64,
    /// Axial lip stiffness `k_par` (`N / m`).
    pub k_par: f64,
    /// Transverse damping `c_perp >= 0` (`N * s / m`).
    pub c_perp: f64,
    /// Axial damping `c_par >= 0` (`N * s / m`).
    pub c_par: f64,
    /// Lip width `w_L` (`m`).
    pub width_m: f64,
    /// Lip channel thickness `d_L` (`m`).
    pub channel_len_m: f64,
    /// Effective axial lip face area `S_L` (`m^2`).
    pub area_sl: f64,
    /// Upper-lower lip collision stiffness `K_c`.
    pub closure_k: f64,
    /// Lip collision exponent `alpha >= 1.5`.
    pub closure_exp: f64,
    /// Positivity shift `C_0 > 0`.
    pub shift_c0: f64,
    /// SAV auxiliary variable for unilateral lip closure.
    pub r_lip: f64,
    /// Lossless audit flag.
    pub lossless_audit: bool,
    /// Step execution counter for Gate G9 verification.
    pub steps_executed: u64,
}

impl Default for LipValve2Dof {
    fn default() -> Self {
        let shift_c0 = 1e-12;
        Self {
            y_perp: 5.0e-4,
            v_perp: 0.0,
            y_par: 0.0,
            v_par: 0.0,
            y0_perp: 5.0e-4,
            y0_par: 0.0,
            mass_kg: 1.5e-4,
            k_perp: 1.2e3,
            k_par: 1.6e3,
            c_perp: 0.08,
            c_par: 0.10,
            width_m: 1.2e-2,
            channel_len_m: 2.0e-3,
            area_sl: 1.1e-4,
            closure_k: 4.0e7,
            closure_exp: 2.0,
            shift_c0,
            r_lip: (2.0 * shift_c0).sqrt(),
            lossless_audit: false,
            steps_executed: 0,
        }
    }
}

impl LipValve2Dof {
    /// Retunes both lip DOFs to target resonance frequency `freq_hz`.
    pub fn tune_frequency_hz(&mut self, freq_hz: f64) {
        let w = std::f64::consts::TAU * freq_hz.clamp(40.0, 2_500.0);
        self.k_perp = self.mass_kg * w * w;
        self.k_par = 1.25 * self.k_perp;
    }

    /// Resets 2-DOF lip state to rest equilibrium without allocating.
    pub fn reset(&mut self) {
        self.y_perp = self.y0_perp;
        self.v_perp = 0.0;
        self.y_par = self.y0_par;
        self.v_par = 0.0;
        let v = self.closure_potential(self.y_perp);
        self.r_lip = (2.0 * (v + self.shift_c0)).sqrt();
    }

    #[inline]
    fn closure_potential(&self, y_perp: f64) -> f64 {
        let ov = (-y_perp).max(0.0);
        if ov <= 0.0 {
            0.0
        } else {
            (self.closure_k / (self.closure_exp + 1.0)) * ov.powf(self.closure_exp + 1.0)
        }
    }

    /// Advances the 2-DOF lip valve coupled to a [`NonlinearEulerHorn1D`].
    pub fn step_with_horn(
        &mut self,
        p_mouth: f64,
        horn: &mut NonlinearEulerHorn1D,
        dt: f64,
    ) -> AeroStepResult {
        let p0 = NonlinearEulerHorn1D::isentropic_pressure(horn.rho[0]);
        let a0_horn =
            (horn.dx * horn.area[0]) / (RHO_AIR * crate::phs::waveguide::C_AIR.powi(2) * dt);
        let (u_in, ext_work, diss) = self.advance_lip_mechanics(p_mouth, p0, p0, Some(a0_horn), dt);
        let (p_ent, p_rad) = horn.step_horn(u_in, dt);
        AeroStepResult {
            p_entrance_pa: p_ent,
            p_radiated_pa: p_rad,
            u_in_m3_s: u_in,
            external_work_j: ext_work,
            dissipated_j: diss,
        }
    }

    /// Advances the 2-DOF lip valve coupled implicitly to a linear [`LossyBore1D`].
    pub fn step_with_bore(
        &mut self,
        p_mouth: f64,
        bore: &mut LossyBore1D,
        dt: f64,
    ) -> AeroStepResult {
        let p0 = bore.p[0];
        let h_eff = self.y_perp.max(0.0);
        let u_f = ReedValve::orifice_flow(
            p_mouth - p0,
            self.width_m * h_eff,
            h_eff,
            self.width_m,
            self.channel_len_m,
        );
        let (a0, p0_free) = bore.entrance_implicit_params(u_f, dt);
        let p0_mid_free = 0.5 * (p0 + p0_free);
        let (u_in, ext_work, diss) =
            self.advance_lip_mechanics(p_mouth, p0, p0_mid_free, Some(a0), dt);
        let (p_ent, p_rad) = bore.step_port(u_in, dt);
        AeroStepResult {
            p_entrance_pa: p_ent,
            p_radiated_pa: p_rad,
            u_in_m3_s: u_in,
            external_work_j: ext_work,
            dissipated_j: diss,
        }
    }

    fn advance_lip_mechanics(
        &mut self,
        p_mouth: f64,
        p0_old: f64,
        p0_mid_free: f64,
        implicit_a0: Option<f64>,
        dt: f64,
    ) -> (f64, f64, f64) {
        self.steps_executed += 1;
        let h = 0.5 * dt;
        let dp = p_mouth - p0_old;
        let h_eff = self.y_perp.max(0.0);
        let aperture = self.width_m * h_eff;
        let u_f = ReedValve::orifice_flow(dp, aperture, h_eff, self.width_m, self.channel_len_m);

        let vel_ch = if aperture > 1e-10 {
            u_f / aperture
        } else {
            0.0
        };
        let p_ch = if p_mouth > 0.0 {
            p_mouth - 0.5 * RHO_AIR * vel_ch * vel_ch
        } else {
            0.0
        };
        let f_perp_aero = self.width_m * self.channel_len_m * p_ch;

        let y_pred = self.y_perp + h * self.v_perp;
        let ov = (-y_pred).max(0.0);
        let g_lip = if ov > 0.0 {
            let v_p = self.closure_potential(y_pred);
            (-self.closure_k * ov.powf(self.closure_exp)) / (2.0 * (v_p + self.shift_c0)).sqrt()
        } else {
            0.0
        };
        let cp = if self.lossless_audit {
            0.0
        } else {
            self.c_perp
        };
        let ca = if self.lossless_audit { 0.0 } else { self.c_par };

        let rhs_perp =
            f_perp_aero - self.k_perp * (self.y_perp - self.y0_perp) - g_lip * self.r_lip;
        let eff_perp = self.mass_kg + h * cp + h * h * (self.k_perp + g_lip * g_lip);
        let vp_mid = (self.mass_kg * self.v_perp + h * rhs_perp) / eff_perp;
        self.y_perp += dt * vp_mid;
        self.v_perp = 2.0 * vp_mid - self.v_perp;
        self.r_lip += dt * g_lip * vp_mid;

        // Implicitly eliminate bore entrance pressure p0_mid = p0_mid_free + (S_L / (2*a0)) * va_mid.
        let acoustic_load =
            implicit_a0.map_or(0.0, |a0| h * self.area_sl * self.area_sl / (2.0 * a0));
        let rhs_par =
            self.area_sl * (p_mouth - p0_mid_free) - self.k_par * (self.y_par - self.y0_par);
        let eff_par = self.mass_kg + h * ca + h * h * self.k_par + acoustic_load;
        let va_mid = (self.mass_kg * self.v_par + h * rhs_par) / eff_par;
        self.y_par += dt * va_mid;
        self.v_par = 2.0 * va_mid - self.v_par;

        let u_in = u_f + self.area_sl * va_mid;
        let diss = dt * ((dp * u_f).max(0.0) + cp * vp_mid * vp_mid + ca * va_mid * va_mid);
        let ext_work = dt * (p_mouth * u_in + f_perp_aero * vp_mid);
        (u_in, ext_work, diss)
    }

    /// Stored 2-DOF lip kinetic + elastic + SAV closure potential energy (J).
    #[inline]
    pub fn hamiltonian_energy_j(&self) -> f64 {
        let d_perp = self.y_perp - self.y0_perp;
        let d_par = self.y_par - self.y0_par;
        0.5 * self.mass_kg * (self.v_perp * self.v_perp + self.v_par * self.v_par)
            + 0.5 * self.k_perp * d_perp * d_perp
            + 0.5 * self.k_par * d_par * d_par
            + 0.5 * self.r_lip * self.r_lip
    }
}
