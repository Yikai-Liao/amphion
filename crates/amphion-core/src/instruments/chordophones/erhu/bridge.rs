//! Monolithic 13-port Woodbury/Schur coupling of Bow, Dual Strings, Hardwood Bridge (`码子`),
//! Viscoelastic Felt Pad (`滤音垫`), Orthotropic Python Skin (`蟒皮`), Berger SAV, and Cavity.
//!
//! Solves all seven coupled physical domains simultaneously through
//! [`DiracJunction::solve_schur_ports`] with zero operator-splitting error and exact
//! Theorem 1 / Theorem 2 discrete energy conservation and power balance.

use super::geometry::{BuiltPythonSkin, BuiltString};
use super::params::ErhuPhysicalSpec;
use super::schur_ops::{
    BowLinearization, StepDamping, add_symmetric_pair_impedance, bridge_slope_mobility,
    commit_bow_and_strings, gather_bridge_slope, predict_bow_3x3, scatter_raw_slice_simd,
    slope_velocity_cross,
};
pub use super::schur_ops::ERHU_SCHUR_PORTS;
use crate::math::simd::{dot_f64, dot3_f64};
use crate::phs::{
    DiracJunction, ElastoPlasticBowRibbon, HelmholtzCavityPort, ModalNonlinearity,
    SchurPortWorkspace, exciter::MAX_RIBBON_POINTS,
};
use fearless_simd::Level;

/// Per-step power-balance & acoustic telemetry returned by [`ErhuBridgeSolver::step`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BridgeStepTelemetry {
    /// Mechanical work injected by the moving horsehair bow over `dt` (J).
    pub external_work_j: f64,
    /// Exact passive dissipation across strings, bow, bridge/felt pad, skin, and cavity (J >= 0).
    pub dissipated_j: f64,
    /// Midpoint Helmholtz air-cavity pressure `p_cav_mid` (Pa).
    pub cavity_pressure_pa: f64,
}

/// 2-DOF Hardwood Bridge (`码子`) + Viscoelastic Felt Filter Pad (`滤音垫`) state and Schur workspace.
#[derive(Clone, Debug)]
pub struct ErhuBridgeSolver {
    /// Bridge vertical plunge velocity `v_b` (m/s).
    pub v_perp: f64,
    /// Bridge-to-skin vertical compression `delta_b` (m).
    pub delta_perp: f64,
    /// Bridge rocking angular velocity proxy `w_rock` (m/s scaled by bridge foot half-span).
    pub v_rock: f64,
    /// Bridge-to-skin rocking compression `delta_rock` (m).
    pub delta_rock: f64,
    /// Bridge plunge mass `m_b` (kg).
    pub mass_perp: f64,
    /// Bridge effective rocking mass `I_b / r_foot^2` (kg).
    pub mass_rock: f64,
    /// Bridge-foot + felt-pad vertical contact stiffness `K_b` (N/m).
    pub stiff_perp: f64,
    /// Bridge-foot + felt-pad rocking contact stiffness `K_{b,theta}` (N/m).
    pub stiff_rock: f64,
    /// Bridge-foot vertical relative damping `R_b` (`N*s/m`).
    pub damp_perp: f64,
    /// Bridge-foot rocking relative damping `R_{b,theta}` (`N*s/m`).
    pub damp_rock: f64,
    /// Felt filter pad (`滤音垫`) vertical shunt damping `R_pad` (`N*s/m`).
    pub pad_damp_perp: f64,
    /// Felt filter pad rocking shunt damping `R_{pad,theta}` (`N*s/m`).
    pub pad_damp_rock: f64,
    /// String-to-bridge plunge projection coefficients `[D4, A4]`.
    pub c_perp: [f64; 2],
    /// String-to-bridge rocking projection coefficients `[D4, A4]`.
    pub c_rock: [f64; 2],
    /// Stack-resident `P = 13` Schur workspace (`DiracJunction::solve_schur_ports`).
    pub ws: SchurPortWorkspace,
    simd_level: Level,
    sav_grad: Box<[f64]>,
    skin_y3: [[f64; 3]; 3],
    str_bow_y: [[[f64; 3]; 3]; 2],
    str_br_y: [f64; 2],
    str_cross_y: [[f64; 3]; 2],
    last_v_rel: [f64; MAX_RIBBON_POINTS],
}

impl ErhuBridgeSolver {
    /// Constructs the bridge + felt-pad solver from verified SI parameters.
    pub fn from_spec(spec: &ErhuPhysicalSpec, skin_padded_len: usize) -> Self {
        let mut s = Self {
            v_perp: 0.0,
            delta_perp: 0.0,
            v_rock: 0.0,
            delta_rock: 0.0,
            mass_perp: 1.45e-3,
            mass_rock: 0.99e-3,
            stiff_perp: 1.85e5,
            stiff_rock: 2.31e5,
            damp_perp: 2.2,
            damp_rock: 1.65,
            pad_damp_perp: 3.4,
            pad_damp_rock: 2.72,
            c_perp: [0.10, 0.095],
            c_rock: [0.095, -0.099],
            ws: SchurPortWorkspace::new(ERHU_SCHUR_PORTS),
            simd_level: Level::new(),
            sav_grad: vec![0.0_f64; skin_padded_len].into_boxed_slice(),
            skin_y3: [[0.0; 3]; 3],
            str_bow_y: [[[0.0; 3]; 3]; 2],
            str_br_y: [0.0; 2],
            str_cross_y: [[0.0; 3]; 2],
            last_v_rel: [0.0; MAX_RIBBON_POINTS],
        };
        s.update_from_spec(spec);
        s
    }

    /// Recomputes cached invariant python-skin `(plunge, rock, area)` mobilities after `prepare()`.
    pub fn refresh_skin_cache(&mut self, skin: &BuiltPythonSkin) {
        let phis: [&[f64]; 3] = [
            &skin.plunge_access.phi,
            &skin.rock_access.phi,
            &skin.area_access.phi,
        ];
        for a in 0..3 {
            for b in a..3 {
                let v = dot3_f64(self.simd_level, phis[a], phis[b], &skin.bank.inv_mid_denom);
                self.skin_y3[a][b] = v;
                self.skin_y3[b][a] = v;
            }
        }
    }

    /// Recomputes cached string bow/bridge mobilities for string `s` after `prepare()` or retune.
    pub fn refresh_string_cache(
        &mut self,
        s: usize,
        string: &BuiltString,
        beta_scale: f64,
        dt: f64,
    ) {
        let h = 0.5 * dt;
        for i in 0..3 {
            for j in i..3 {
                let v = string
                    .bank
                    .port_mobility(&string.bow_accesses[i], &string.bow_accesses[j]);
                self.str_bow_y[s][i][j] = v;
                self.str_bow_y[s][j][i] = v;
            }
            self.str_cross_y[s][i] = slope_velocity_cross(
                &string.bank,
                &string.bridge_beta,
                beta_scale,
                &string.bow_accesses[i].phi,
                h,
            );
        }
        self.str_br_y[s] =
            bridge_slope_mobility(&string.bank, &string.bridge_beta, beta_scale, dt);
    }

    /// Updates continuous SI bridge and felt-pad parameters without allocating.
    pub fn update_from_spec(&mut self, spec: &ErhuPhysicalSpec) {
        self.mass_perp = spec.bridge_mass_kg.max(1e-4);
        self.mass_rock = 0.68 * self.mass_perp;
        self.stiff_perp = spec.bridge_stiff_n_m.max(1e3);
        self.stiff_rock = 1.25 * self.stiff_perp;
        self.damp_perp = spec.bridge_damp_ns_m.max(0.0);
        self.damp_rock = 0.75 * self.damp_perp;
        self.pad_damp_perp = spec.felt_pad_damp_ns_m.max(0.0);
        self.pad_damp_rock = 0.80 * self.pad_damp_perp;
        // String-over-bridge break-angle lever transformer (~sin(7..10 deg)): maps python-skin
        // admittance into the measured 60..300 N*s/m Huqin bridge impedance range.
        let r = spec.bridge_rock_ratio.clamp(0.1, 2.5);
        let break_lever = spec.bridge_break_lever.clamp(0.05, 0.25);
        let norm = (1.0 + r * r).sqrt();
        let cp = break_lever / norm;
        let cr = break_lever * r / norm;
        // Outer A4 string has lower wave impedance (Z0 = 0.14 vs D4's 0.21 N*s/m) and sits
        // slightly closer to the rocking corner of the bridge foot, balancing D4/A4 projection.
        self.c_perp = [0.92 * cp, 1.18 * cp];
        self.c_rock = [0.92 * cr, -1.22 * cr];
    }

    /// Clears dynamic bridge velocities and spring compressions.
    pub fn reset(&mut self) {
        self.v_perp = 0.0;
        self.delta_perp = 0.0;
        self.v_rock = 0.0;
        self.delta_rock = 0.0;
        self.last_v_rel = [0.0; MAX_RIBBON_POINTS];
    }

    /// Exact stored bridge kinetic + bridge-foot spring potential energy (J).
    #[inline]
    pub fn hamiltonian_energy_j(&self) -> f64 {
        0.5 * self.mass_perp * self.v_perp * self.v_perp
            + 0.5 * self.stiff_perp * self.delta_perp * self.delta_perp
            + 0.5 * self.mass_rock * self.v_rock * self.v_rock
            + 0.5 * self.stiff_rock * self.delta_rock * self.delta_rock
    }

    /// Advances one exact monolithic 13-port coupled step across all seven domains.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        strings: &mut [BuiltString; 2],
        beta_scales: [f64; 2],
        active_str: usize,
        bow: &mut ElastoPlasticBowRibbon,
        skin: &mut BuiltPythonSkin,
        cavity: &mut HelmholtzCavityPort,
        dt: f64,
        lossless: bool,
    ) -> BridgeStepTelemetry {
        strings[0].bank.predict_midpoint_simd(dt);
        strings[1].bank.predict_midpoint_simd(dt);
        skin.bank.predict_midpoint_simd(dt);

        let (r_old, has_sav) = match skin.bank.eval_sav_gradient() {
            Some((_, g_slice, r)) => {
                let n = self.sav_grad.len().min(g_slice.len());
                self.sav_grad[..n].copy_from_slice(&g_slice[..n]);
                (r, true)
            }
            None => {
                self.sav_grad.fill(0.0);
                (0.0, false)
            }
        };

        let v_skin_n = skin.bank.current_port_displacement(&skin.area_access);
        let p_cav_0 = cavity.k_air * (cavity.q_h - v_skin_n);
        let f_foot_0 = self.stiff_perp * self.delta_perp;
        let m_foot_0 = self.stiff_rock * self.delta_rock;
        let damp = self.step_damping(cavity, lossless);

        let mut y_base = [[0.0_f64; ERHU_SCHUR_PORTS]; ERHU_SCHUR_PORTS];
        let mut w0_base = [0.0_f64; ERHU_SCHUR_PORTS];
        self.assemble_mobilities_and_base_flows(
            strings,
            beta_scales,
            active_str,
            skin,
            cavity,
            r_old,
            has_sav,
            [f_foot_0, m_foot_0, p_cav_0],
            dt,
            &mut y_base,
            &mut w0_base,
        );

        let lin = self.solve_coupled_schur(
            bow, active_str, cavity, has_sav, damp, &y_base, &w0_base, dt,
        );
        let (ext_work, bow_str_diss) = commit_bow_and_strings(
            &self.ws,
            strings,
            beta_scales,
            active_str,
            bow,
            &lin,
            dt,
            lossless,
        );
        let (body_diss, p_cav_mid) = self.commit_bridge_skin_cavity(
            skin,
            cavity,
            r_old,
            has_sav,
            [f_foot_0, m_foot_0, p_cav_0],
            damp,
            dt,
        );
        BridgeStepTelemetry {
            external_work_j: ext_work,
            dissipated_j: bow_str_diss + body_diss,
            cavity_pressure_pa: p_cav_mid,
        }
    }

    #[inline]
    fn step_damping(&self, cavity: &HelmholtzCavityPort, lossless: bool) -> StepDamping {
        if lossless {
            StepDamping {
                rb_p: 0.0,
                rb_r: 0.0,
                rp_p: 0.0,
                rp_r: 0.0,
                rh_eff: 0.0,
            }
        } else {
            StepDamping {
                rb_p: self.damp_perp,
                rb_r: self.damp_rock,
                rp_p: self.pad_damp_perp,
                rp_r: self.pad_damp_rock,
                rh_eff: cavity.r_h,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_mobilities_and_base_flows(
        &self,
        strings: &[BuiltString; 2],
        beta_scales: [f64; 2],
        active_str: usize,
        skin: &BuiltPythonSkin,
        cavity: &HelmholtzCavityPort,
        r_old: f64,
        has_sav: bool,
        restoring0: [f64; 3],
        dt: f64,
        y: &mut [[f64; ERHU_SCHUR_PORTS]; ERHU_SCHUR_PORTS],
        w0: &mut [f64; ERHU_SCHUR_PORTS],
    ) {
        let [f_foot_0, m_foot_0, p_cav_0] = restoring0;
        let h = 0.5 * dt;
        let s_act = &strings[active_str];
        let br_act = 3 + active_str;
        for i in 0..3 {
            w0[i] = s_act.bank.gather_port_velocity(&s_act.bow_accesses[i]);
            y[i][..3].copy_from_slice(&self.str_bow_y[active_str][i]);
            let cross = self.str_cross_y[active_str][i];
            y[br_act][i] = cross;
            y[i][br_act] = -cross;
        }
        for s in 0..2 {
            w0[3 + s] = gather_bridge_slope(
                self.simd_level,
                &strings[s].bank,
                &strings[s].bridge_beta,
                beta_scales[s],
            );
            y[3 + s][3 + s] = self.str_br_y[s];
        }
        let (inv_mp, inv_mr) = (1.0 / self.mass_perp, 1.0 / self.mass_rock);
        y[5][5] = inv_mp;
        y[6][6] = inv_mr;
        w0[5] = self.v_perp - h * inv_mp * f_foot_0;
        w0[6] = self.v_rock - h * inv_mr * m_foot_0;

        for a in 0..3 {
            y[7 + a][7..10].copy_from_slice(&self.skin_y3[a]);
        }
        let v_skin = [
            skin.bank.gather_port_velocity(&skin.plunge_access),
            skin.bank.gather_port_velocity(&skin.rock_access),
            skin.bank.gather_port_velocity(&skin.area_access),
        ];
        for a in 0..3 {
            w0[7 + a] = v_skin[a]
                + h * (y[7 + a][7] * f_foot_0 + y[7 + a][8] * m_foot_0 + y[7 + a][9] * p_cav_0);
        }
        if has_sav {
            let n = skin.bank.padded_len;
            let g = &self.sav_grad[..n];
            let inv_d = &skin.bank.inv_mid_denom[..n];
            let v_sav = dot_f64(self.simd_level, g, &skin.bank.p_mid[..n]);
            let y11_7 = dot3_f64(self.simd_level, g, &skin.plunge_access.phi[..n], inv_d);
            let y11_8 = dot3_f64(self.simd_level, g, &skin.rock_access.phi[..n], inv_d);
            let y11_9 = dot3_f64(self.simd_level, g, &skin.area_access.phi[..n], inv_d);
            let y11_11 = dot3_f64(self.simd_level, g, g, inv_d);
            (y[11][7], y[7][11]) = (y11_7, y11_7);
            (y[11][8], y[8][11]) = (y11_8, y11_8);
            (y[11][9], y[9][11]) = (y11_9, y11_9);
            y[11][11] = y11_11;
            w0[11] = v_sav + h * (y11_7 * f_foot_0 + y11_8 * m_foot_0 + y11_9 * p_cav_0);
        }
        let inv_mh = 1.0 / cavity.mass_h;
        y[10][10] = inv_mh;
        w0[10] = (cavity.p_h - h * p_cav_0) * inv_mh;
        y[12][12] = 1.0;
        w0[12] = r_old;
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_coupled_schur(
        &mut self,
        bow: &ElastoPlasticBowRibbon,
        active_str: usize,
        cavity: &HelmholtzCavityPort,
        has_sav: bool,
        damp: StepDamping,
        y_base: &[[f64; ERHU_SCHUR_PORTS]; ERHU_SCHUR_PORTS],
        w0_base: &[f64; ERHU_SCHUR_PORTS],
        dt: f64,
    ) -> BowLinearization {
        let h = 0.5 * dt;
        let br_act = 3 + active_str;
        let mut v_rel_pred = self.last_v_rel;
        if bow.bow_force_n <= 1e-12 {
            for j in 0..3 {
                v_rel_pred[j] = bow.bow_vel_m_s - w0_base[j];
            }
        }
        let mut lin = BowLinearization::zero();
        if bow.bow_force_n > 1e-12 {
            predict_bow_3x3(bow, y_base, w0_base, dt, &mut v_rel_pred, &mut lin);
        }
        let (z_fp, z_fr, z_air) = (
            h * self.stiff_perp + damp.rb_p,
            h * self.stiff_rock + damp.rb_r,
            h * cavity.k_air,
        );
        let passes = 1 + bow.refinement_iters.min(2);
        for _ in 0..passes {
            bow.evaluate_passive_port_full(
                &v_rel_pred,
                dt,
                &mut lin.z_bow,
                &mut lin.f_mem,
                &mut lin.gamma,
                &mut lin.sigma1,
            );
            self.ws.clear(ERHU_SCHUR_PORTS);
            for i in 0..ERHU_SCHUR_PORTS {
                self.ws.w0[i] = w0_base[i];
                self.ws.y_port[i][..ERHU_SCHUR_PORTS].copy_from_slice(&y_base[i]);
            }
            let mut f_drive = [0.0_f64; 3];
            for m in 0..3 {
                f_drive[m] = lin.z_bow[m] * bow.bow_vel_m_s + lin.f_mem[m];
                self.ws.add_passive_impedance(m, lin.z_bow[m]);
            }
            for i in [0_usize, 1, 2, br_act] {
                let shift =
                    y_base[i][0] * f_drive[0] + y_base[i][1] * f_drive[1] + y_base[i][2] * f_drive[2];
                self.ws.w0[i] += h * shift;
            }
            self.ws.add_skew_coupling(3, 5, self.c_perp[0]);
            self.ws.add_skew_coupling(3, 6, self.c_rock[0]);
            self.ws.add_skew_coupling(4, 5, self.c_perp[1]);
            self.ws.add_skew_coupling(4, 6, self.c_rock[1]);
            add_symmetric_pair_impedance(&mut self.ws, 5, 7, z_fp);
            self.ws.add_passive_impedance(5, damp.rp_p);
            add_symmetric_pair_impedance(&mut self.ws, 6, 8, z_fr);
            self.ws.add_passive_impedance(6, damp.rp_r);
            add_symmetric_pair_impedance(&mut self.ws, 9, 10, z_air);
            self.ws.add_passive_impedance(10, damp.rh_eff);
            if has_sav {
                self.ws.add_skew_coupling(11, 12, -1.0);
            }
            DiracJunction::solve_schur_ports(&mut self.ws, dt);
            for j in 0..3 {
                v_rel_pred[j] = bow.bow_vel_m_s - self.ws.w_sol[j];
            }
        }
        self.last_v_rel = v_rel_pred;
        lin
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_bridge_skin_cavity(
        &mut self,
        skin: &mut BuiltPythonSkin,
        cavity: &mut HelmholtzCavityPort,
        r_old: f64,
        has_sav: bool,
        restoring0: [f64; 3],
        damp: StepDamping,
        dt: f64,
    ) -> (f64, f64) {
        let [f_foot_0, m_foot_0, p_cav_0] = restoring0;
        let h = 0.5 * dt;
        let w = self.ws.w_sol;
        let f_skin_perp = f_foot_0 + (h * self.stiff_perp + damp.rb_p) * (w[5] - w[7]);
        let m_skin_rock = m_foot_0 + (h * self.stiff_rock + damp.rb_r) * (w[6] - w[8]);
        let p_cav_mid = p_cav_0 + (h * cavity.k_air) * (w[10] - w[9]);

        self.v_perp = 2.0 * w[5] - self.v_perp;
        self.delta_perp += dt * (w[5] - w[7]);
        self.v_rock = 2.0 * w[6] - self.v_rock;
        self.delta_rock += dt * (w[6] - w[8]);

        let mut diss = dt
            * (damp.rb_p * (w[5] - w[7]).powi(2)
                + damp.rp_p * w[5] * w[5]
                + damp.rb_r * (w[6] - w[8]).powi(2)
                + damp.rp_r * w[6] * w[6]
                + damp.rh_eff * w[10] * w[10]);

        skin.bank
            .scatter_midpoint_simd(&skin.plunge_access, f_skin_perp, dt);
        skin.bank
            .scatter_midpoint_simd(&skin.rock_access, m_skin_rock, dt);
        skin.bank
            .scatter_midpoint_simd(&skin.area_access, p_cav_mid, dt);
        if has_sav {
            scatter_raw_slice_simd(self.simd_level, &mut skin.bank, &self.sav_grad, -w[12], dt);
            if let Some(ModalNonlinearity::QuarticStretching { r_sav, .. }) =
                &mut skin.bank.nonlinear
            {
                *r_sav = 2.0 * w[12] - r_old;
            }
            skin.bank.sav_steps_executed += 1;
        }
        diss += skin.bank.midpoint_dissipation_j(dt);
        skin.bank.reflect_state_simd();

        cavity.p_h = 2.0 * cavity.mass_h * w[10] - cavity.p_h;
        cavity.q_h += dt * w[10];
        cavity.steps_executed += 1;
        (diss, p_cav_mid)
    }
}
