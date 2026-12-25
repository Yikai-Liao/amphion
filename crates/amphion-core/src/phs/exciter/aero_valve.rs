//! Woodwind aeroacoustic valves: regularized Bernoulli-Poiseuille single/double reed
//! (`ReedValve`) and convective flute jet-vortex dipole (`JetVortexValve`).
//!
//! The brass 2-DOF lip valve lives in [`crate::phs::exciter::lip_valve`] and is re-exported here.

use crate::phs::waveguide::{LossyBore1D, RHO_AIR};

pub use crate::phs::exciter::lip_valve::LipValve2Dof;

const MU_AIR: f64 = 1.825e-5;

/// Per-step aeroacoustic coupling output and exact power-balance telemetry.
#[derive(Clone, Copy, Debug, Default)]
pub struct AeroStepResult {
    /// Bore/horn entrance acoustic pressure (`Pa`).
    pub p_entrance_pa: f64,
    /// Open-end or bell radiated acoustic pressure (`Pa`).
    pub p_radiated_pa: f64,
    /// Total entrance volume velocity injected into the bore (`m^3 / s`).
    pub u_in_m3_s: f64,
    /// External pneumatic blowing work `dt * p_mouth * u_in` (`J`).
    pub external_work_j: f64,
    /// Valve + orifice passive dissipation over the step (`J >= 0`).
    pub dissipated_j: f64,
}

/// Physically regularized single/double reed valve (Maugeais & Dalmont, Acta Acustica 2026)
/// with SAV progressive curved-lay closure and exact implicit bore-entrance coupling.
#[derive(Clone, Debug)]
pub struct ReedValve {
    /// Reed tip displacement `y` (`m`, `y > 0` open, `y <= 0` closed against lay).
    pub y: f64,
    /// Reed tip velocity `v_y` (`m / s`).
    pub v_y: f64,
    /// Equilibrium rest opening `y_0` (`m`).
    pub y0: f64,
    /// Effective reed modal mass `m_r` (`kg`).
    pub mass_kg: f64,
    /// Reed viscoelastic damping `c_r >= 0` (`N * s / m`).
    pub damping_c: f64,
    /// Reed linear bending stiffness `k_r > 0` (`N / m`).
    pub stiffness_k: f64,
    /// Effective reed pressure surface area `S_r` (`m^2`).
    pub area_sr: f64,
    /// Reed channel width `w` (`m`).
    pub width_m: f64,
    /// Reed channel viscous length `l_c` (`m`).
    pub channel_len_m: f64,
    /// Curved-lay contact onset threshold `y_lay` (`m`).
    pub lay_threshold_m: f64,
    /// Progressive curved-lay stiffness `K_lay`.
    pub lay_stiffness_k: f64,
    /// Progressive curved-lay exponent `alpha >= 1.5`.
    pub lay_exponent: f64,
    /// Positivity shift `C_0 > 0`.
    pub shift_c0: f64,
    /// SAV auxiliary variable `r_lay = sqrt(2 * (V_lay(y) + C_0))`.
    pub r_lay: f64,
    /// Lossless audit flag (zeros reed damping & orifice flow when `p_mouth == 0`).
    pub lossless_audit: bool,
    /// Step execution counter for Gate G9 verification.
    pub steps_executed: u64,
}

impl Default for ReedValve {
    fn default() -> Self {
        let shift_c0 = 1e-12;
        Self {
            y: 4.5e-4,
            v_y: 0.0,
            y0: 4.5e-4,
            mass_kg: 1.8e-5,
            damping_c: 0.045,
            stiffness_k: 450.0,
            area_sr: 1.4e-4,
            width_m: 1.3e-2,
            channel_len_m: 1.2e-3,
            lay_threshold_m: 6.0e-5,
            lay_stiffness_k: 2.5e7,
            lay_exponent: 2.2,
            shift_c0,
            r_lay: (2.0 * shift_c0).sqrt(),
            lossless_audit: false,
            steps_executed: 0,
        }
    }
}

impl ReedValve {
    /// Exact closed-form `C^1` Bernoulli-Poiseuille orifice volume velocity (Maugeais & Dalmont 2026):
    /// `u_f = sgn(dp) * (-R_v + sqrt(R_v^2 + 4 * R_b * |dp|)) / (2 * R_b)`.
    #[inline]
    pub fn orifice_flow(
        delta_p: f64,
        aperture_area: f64,
        h_eff: f64,
        width: f64,
        channel_len: f64,
    ) -> f64 {
        let a = aperture_area.max(0.0);
        if a <= 1e-12 || delta_p == 0.0 {
            return 0.0;
        }
        let h_min = 8.0e-6;
        let r_v = 12.0 * MU_AIR * channel_len.max(1e-5)
            / (width.max(1e-4) * (h_eff.max(0.0).powi(3) + h_min * h_min * h_min));
        let r_b = RHO_AIR / (2.0 * a * a);
        let mag = (-r_v + (r_v * r_v + 4.0 * r_b * delta_p.abs()).sqrt()) / (2.0 * r_b);
        delta_p.signum() * mag
    }

    /// Resets reed mechanics to equilibrium rest opening without allocating.
    pub fn reset(&mut self) {
        self.y = self.y0;
        self.v_y = 0.0;
        let v = self.lay_potential(self.y);
        self.r_lay = (2.0 * (v + self.shift_c0)).sqrt();
    }

    #[inline]
    fn lay_potential(&self, y: f64) -> f64 {
        let ov = (self.lay_threshold_m - y).max(0.0);
        if ov <= 0.0 {
            0.0
        } else {
            (self.lay_stiffness_k / (self.lay_exponent + 1.0)) * ov.powf(self.lay_exponent + 1.0)
        }
    }

    /// Advances reed mechanics + SAV curved-lay closure coupled implicitly to `bore` entrance.
    pub fn step_with_bore(
        &mut self,
        p_mouth: f64,
        bore: &mut LossyBore1D,
        dt: f64,
    ) -> AeroStepResult {
        self.steps_executed += 1;
        let h = 0.5 * dt;
        let p0 = bore.p[0];
        let dp = p_mouth - p0;
        let h_eff = self.y.max(0.0);
        let u_f = Self::orifice_flow(
            dp,
            self.width_m * h_eff,
            h_eff,
            self.width_m,
            self.channel_len_m,
        );

        let y_pred = self.y + h * self.v_y;
        let ov = (self.lay_threshold_m - y_pred).max(0.0);
        let g_lay = if ov > 0.0 {
            let v_p = self.lay_potential(y_pred);
            (-self.lay_stiffness_k * ov.powf(self.lay_exponent))
                / (2.0 * (v_p + self.shift_c0)).sqrt()
        } else {
            0.0
        };

        // Exact closed-form implicit elimination of bore entrance node p0_mid = p0_mid_free - (S_r/(2*a0))*v_mid.
        let (a0, p0_free) = bore.entrance_implicit_params(u_f, dt);
        let p0_mid_free = 0.5 * (p0 + p0_free);
        let c_eff = if self.lossless_audit {
            0.0
        } else {
            self.damping_c
        };
        let acoustic_load = h * self.area_sr * self.area_sr / (2.0 * a0);
        let rhs_f = -self.area_sr * (p_mouth - p0_mid_free)
            - self.stiffness_k * (self.y - self.y0)
            - g_lay * self.r_lay;
        let eff_mass =
            self.mass_kg + h * c_eff + h * h * (self.stiffness_k + g_lay * g_lay) + acoustic_load;
        let v_mid = (self.mass_kg * self.v_y + h * rhs_f) / eff_mass;
        self.y += dt * v_mid;
        self.v_y = 2.0 * v_mid - self.v_y;
        self.r_lay += dt * g_lay * v_mid;

        let u_in = u_f - self.area_sr * v_mid;
        let (p_ent, p_rad) = bore.step_port(u_in, dt);
        let diss_orifice = (dp * u_f).max(0.0);
        let diss_reed = c_eff * v_mid * v_mid;
        AeroStepResult {
            p_entrance_pa: p_ent,
            p_radiated_pa: p_rad,
            u_in_m3_s: u_in,
            external_work_j: dt * p_mouth * u_in,
            dissipated_j: dt * (diss_orifice + diss_reed),
        }
    }

    /// Stored reed kinetic + bending potential + SAV curved-lay energy (J).
    #[inline]
    pub fn hamiltonian_energy_j(&self) -> f64 {
        let dy = self.y - self.y0;
        0.5 * self.mass_kg * self.v_y * self.v_y
            + 0.5 * self.stiffness_k * dy * dy
            + 0.5 * self.r_lay * self.r_lay
    }
}

/// Concert Flute / flue organ convective jet-delay dipole + passive quadratic vortex resistance
/// (Verge et al. 1997; Fabre et al. 1996; Auvray et al. 2014).
#[derive(Clone, Debug)]
pub struct JetVortexValve {
    /// Embouchure window length `W` (`m`).
    pub window_len_m: f64,
    /// Jet flue slit height `h` (`m`).
    pub jet_height_m: f64,
    /// Jet width across labium `H_j` (`m`).
    pub jet_width_m: f64,
    /// Bickley jet half-width `b` (`m`).
    pub bickley_b_m: f64,
    /// Labium vertical offset `y_0` (`m`).
    pub labium_offset_m: f64,
    /// Embouchure acoustic cross-sectional area `S_emb` (`m^2`).
    pub emb_area_m2: f64,
    /// Vena contracta coefficient `alpha_vc ~ 0.6`.
    pub alpha_vc: f64,
    /// Convective speed ratio `U_c / U_j ~ 0.4`.
    pub convective_ratio: f64,
    delay_buf: Box<[f64]>,
    write_idx: usize,
    lp_state: f64,
    prev_q_in: f64,
    /// Staggered embouchure acoustic volume velocity `u_emb^{n+1/2}` (`m^3 / s`).
    pub u_emb: f64,
    /// Previous half-step embouchure velocity `u_emb^{n-1/2}` for exact staggered Hamiltonian.
    pub u_emb_prev: f64,
    /// Effective embouchure acoustic inertance (`kg / m^4`).
    pub l_emb: f64,
    /// Lossless audit flag (zeros vortex drag when `p_mouth == 0`).
    pub lossless_audit: bool,
    /// Step execution counter for Gate G9 verification.
    pub steps_executed: u64,
}

impl JetVortexValve {
    /// Creates a flute embouchure jet-vortex valve sized for `max_sample_rate_hz`.
    pub fn new(max_sample_rate_hz: f64) -> Self {
        let cap = ((0.015 * max_sample_rate_hz.max(48_000.0)).ceil() as usize).max(64);
        let emb_area_m2 = 8.5e-5;
        Self {
            window_len_m: 9.0e-3,
            jet_height_m: 1.1e-3,
            jet_width_m: 1.0e-2,
            bickley_b_m: 1.4e-3,
            labium_offset_m: 2.0e-4,
            emb_area_m2,
            alpha_vc: 0.60,
            convective_ratio: 0.40,
            delay_buf: vec![0.0_f64; cap].into_boxed_slice(),
            write_idx: 0,
            lp_state: 0.0,
            prev_q_in: 0.0,
            u_emb: 0.0,
            u_emb_prev: 0.0,
            l_emb: RHO_AIR * 0.022 / emb_area_m2,
            lossless_audit: false,
            steps_executed: 0,
        }
    }

    /// Resets delay line and embouchure flow without allocating.
    pub fn reset(&mut self) {
        self.delay_buf.fill(0.0);
        self.write_idx = 0;
        self.lp_state = 0.0;
        self.prev_q_in = 0.0;
        self.u_emb = 0.0;
        self.u_emb_prev = 0.0;
    }

    /// Advances exact staggered embouchure port + convective jet dipole + passive vortex drag.
    pub fn step_with_bore(
        &mut self,
        p_mouth: f64,
        bore: &mut LossyBore1D,
        dt: f64,
    ) -> AeroStepResult {
        self.steps_executed += 1;
        // 1. Feed staggered embouchure flow u_emb^{n+1/2} into bore -> yields p_ent^{n+1}.
        let u_in = self.u_emb;
        self.u_emb_prev = u_in;
        let (p_ent, p_rad) = bore.step_port(u_in, dt);
        let u_m = u_in / self.emb_area_m2;

        // 2. Active convective jet dipole vanishes identically when p_mouth <= 0.
        let (dp_jet, ext_work) = if p_mouth > 1e-6 {
            let u_j = (2.0 * p_mouth / RHO_AIR).sqrt();
            let u_c = (self.convective_ratio * u_j).max(1.0);
            let tau_samples =
                (self.window_len_m / (u_c * dt)).clamp(1.0, (self.delay_buf.len() - 2) as f64);
            let fc = (0.25 * u_j / self.jet_height_m).min(0.42 / dt);
            let alpha_lp = (1.0 - (-std::f64::consts::TAU * fc * dt).exp()).clamp(0.01, 0.99);
            self.lp_state += alpha_lp * ((u_m / u_j.max(0.5)) - self.lp_state);

            let cap = self.delay_buf.len();
            self.delay_buf[self.write_idx] = self.lp_state;
            let delayed = read_frac_delay(&self.delay_buf, self.write_idx, tau_samples);
            self.write_idx = (self.write_idx + 1) % cap;

            let eta = -self.jet_height_m * 3.5 * delayed;
            let q_in = 0.5
                * self.jet_width_m
                * u_j
                * self.bickley_b_m
                * (1.0 + ((eta - self.labium_offset_m) / self.bickley_b_m).tanh());
            let dq_dt = (q_in - self.prev_q_in) / dt;
            self.prev_q_in = q_in;
            let delta_d =
                (4.0 / std::f64::consts::PI) * (2.0 * self.jet_height_m * self.window_len_m).sqrt();
            let dp = (RHO_AIR * delta_d / self.emb_area_m2) * dq_dt;
            (dp, dt * dp * u_in)
        } else {
            self.prev_q_in = 0.0;
            (0.0, 0.0)
        };

        // 3. Exact staggered passive embouchure inductor + implicit quadratic vortex resistance >= 0.
        let r_vortex = if self.lossless_audit {
            0.0
        } else {
            RHO_AIR * u_m.abs() / (2.0 * self.alpha_vc * self.alpha_vc * self.emb_area_m2)
        };
        let l_dt = self.l_emb / dt;
        let u_next = ((l_dt - 0.5 * r_vortex) * u_in + (dp_jet - p_ent)) / (l_dt + 0.5 * r_vortex);
        let u_mid = 0.5 * (u_next + u_in);
        self.u_emb = u_next;

        AeroStepResult {
            p_entrance_pa: p_ent,
            p_radiated_pa: p_rad,
            u_in_m3_s: u_in,
            external_work_j: ext_work,
            dissipated_j: dt * r_vortex * u_mid * u_mid,
        }
    }

    /// Exact staggered embouchure inertance energy `0.5 * L_emb * u^{n+1/2} * u^{n-1/2}` (J).
    #[inline]
    pub fn hamiltonian_energy_j(&self) -> f64 {
        0.5 * self.l_emb * self.u_emb * self.u_emb_prev
    }
}

#[inline]
fn read_frac_delay(buf: &[f64], write_idx: usize, delay_samples: f64) -> f64 {
    let cap = buf.len();
    let d_int = delay_samples.floor() as usize;
    let frac = delay_samples - d_int as f64;
    let i0 = (write_idx + cap - (d_int % cap)) % cap;
    let i1 = (write_idx + cap - ((d_int + 1) % cap)) % cap;
    buf[i0] * (1.0 - frac) + buf[i1] * frac
}
