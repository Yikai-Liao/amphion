//! Monolithic 10-port Woodbury/Schur solver for 4-string bowed chordophones
//! (`[0..3]` active bow ribbon, `[3..7]` 4 vertical string bridge-slope ports,
//! `[7]` corpus bridge velocity, `[8]` corpus piston area, `[9]` Helmholtz cavity)
//! plus exact 5-port conservative horizontal bridge-slope coupling.

use super::corpus::BowedCorpus;
use super::params::NUM_BOWED_STRINGS;
use super::string::{BOW_RIBBON_PTS, BowedString, HORIZ_MODES, TRANS_MODES};
use crate::math::simd::{dot_f64, dot3_f64};
use crate::phs::{
    DiracJunction, ElastoPlasticBowRibbon, ModalBank, PrimitiveUsageCounters, SchurPortWorkspace,
    exciter::MAX_RIBBON_POINTS,
};
use fearless_simd::Level;

/// Monolithic vertical bowed-string + corpus + Helmholtz cavity Schur port count.
pub const BOWED_SCHUR_PORTS: usize = 10;
/// Conservative horizontal polarization bridge-slope Schur port count (`4 strings + corpus`).
pub const HORIZ_SCHUR_PORTS: usize = 5;

/// Per-substep physical work, dissipation, and acoustic cavity pressure telemetry.
#[derive(Clone, Copy, Debug, Default)]
pub struct BowedSchurTelemetry {
    /// Mechanical work injected by the moving horsehair bow over `dt` (`J`).
    pub external_work_j: f64,
    /// Exact physical passive dissipation across bow, strings, corpus, and cavity (`J >= 0`).
    pub dissipated_j: f64,
    /// Midpoint f-hole neck inward volume velocity `u_h_mid = w_sol[9]` (`m^3 / s`).
    pub cavity_flow_m3_s: f64,
}

/// Converged 3-point Dupont elasto-plastic bow linearization evaluated at the midpoint.
#[derive(Clone, Copy, Debug)]
struct BowLinearization {
    z_bow: [f64; MAX_RIBBON_POINTS],
    f_mem: [f64; MAX_RIBBON_POINTS],
    gamma: [f64; MAX_RIBBON_POINTS],
    sigma1: [f64; MAX_RIBBON_POINTS],
}

impl BowLinearization {
    const fn zero() -> Self {
        Self {
            z_bow: [0.0; MAX_RIBBON_POINTS],
            f_mem: [0.0; MAX_RIBBON_POINTS],
            gamma: [0.0; MAX_RIBBON_POINTS],
            sigma1: [0.0; MAX_RIBBON_POINTS],
        }
    }
}

/// Stack-resident monolithic Schur solver & mobility cache for [`super::BowedStringInstrument`].
#[derive(Clone, Debug)]
pub struct BowedSchurSolver {
    ws: SchurPortWorkspace,
    simd_level: Level,
    str_bow_y: [[[f64; BOW_RIBBON_PTS]; BOW_RIBBON_PTS]; NUM_BOWED_STRINGS],
    str_br_y: [f64; NUM_BOWED_STRINGS],
    str_cross_y: [[f64; BOW_RIBBON_PTS]; NUM_BOWED_STRINGS],
    corp_y2: [[f64; 2]; 2],
    last_v_rel: [f64; MAX_RIBBON_POINTS],
    last_active_str: usize,
}

impl BowedSchurSolver {
    /// Creates a pre-allocated zero-heap Schur solver.
    pub fn new() -> Self {
        Self {
            ws: SchurPortWorkspace::new(BOWED_SCHUR_PORTS),
            simd_level: Level::new(),
            str_bow_y: [[[0.0; BOW_RIBBON_PTS]; BOW_RIBBON_PTS]; NUM_BOWED_STRINGS],
            str_br_y: [0.0; NUM_BOWED_STRINGS],
            str_cross_y: [[0.0; BOW_RIBBON_PTS]; NUM_BOWED_STRINGS],
            corp_y2: [[0.0; 2]; 2],
            last_v_rel: [0.0; MAX_RIBBON_POINTS],
            last_active_str: 0,
        }
    }

    /// Clears dynamic relative-velocity predictor memory without allocating.
    pub fn reset(&mut self) {
        self.last_v_rel = [0.0; MAX_RIBBON_POINTS];
    }

    /// Gate G9 execution counters from [`DiracJunction::solve_schur_ports`].
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        self.ws.usage_counters()
    }

    /// Recomputes cached invariant corpus `(bridge_v, cavity_area)` mobilities after `prepare()`.
    pub fn refresh_corpus_cache(&mut self, corpus: &BowedCorpus) {
        let inv_d = &corpus.shell_bank.inv_mid_denom;
        let pv = &corpus.bridge_v_acc.phi;
        let pa = &corpus.cavity_area_acc.phi;
        let y00 = dot3_f64(self.simd_level, pv, pv, inv_d);
        let y01 = dot3_f64(self.simd_level, pv, pa, inv_d);
        let y11 = dot3_f64(self.simd_level, pa, pa, inv_d);
        self.corp_y2 = [[y00, y01], [y01, y11]];
    }

    /// Recomputes cached string bow/bridge-slope mobilities for string `s` after retune/prepare.
    pub fn refresh_string_cache(
        &mut self,
        s: usize,
        st: &BowedString,
        beta_scale: f64,
        dt_sub: f64,
    ) {
        let h = 0.5 * dt_sub;
        for i in 0..BOW_RIBBON_PTS {
            for j in i..BOW_RIBBON_PTS {
                let v = st
                    .bowed_bank
                    .port_mobility(&st.bow_accesses[i], &st.bow_accesses[j]);
                self.str_bow_y[s][i][j] = v;
                self.str_bow_y[s][j][i] = v;
            }
            self.str_cross_y[s][i] = slope_velocity_cross(
                &st.bowed_bank,
                &st.bridge_v_beta,
                beta_scale,
                &st.bow_accesses[i].phi,
                h,
            );
        }
        self.str_br_y[s] =
            bridge_slope_mobility(&st.bowed_bank, &st.bridge_v_beta, beta_scale, dt_sub);
    }

    /// Advances one exact monolithic 10-port midpoint substep across bow, 4 vertical strings,
    /// arched wooden corpus shell, and compressible f-hole Helmholtz air cavity.
    #[allow(clippy::too_many_arguments)]
    pub fn step_monolithic(
        &mut self,
        strings: &mut [BowedString],
        beta_scales: [f64; NUM_BOWED_STRINGS],
        active_str: usize,
        corpus: &mut BowedCorpus,
        c_bridge: f64,
        dt_sub: f64,
        lossless: bool,
    ) -> BowedSchurTelemetry {
        let mut extra_diss = 0.0_f64;
        if active_str != self.last_active_str {
            self.last_v_rel = [0.0; MAX_RIBBON_POINTS];
            self.last_active_str = active_str;
        }
        // Relax any non-active string's residual lifted bow bristles passively (exact ledger).
        for (s, st) in strings.iter_mut().enumerate().take(NUM_BOWED_STRINGS) {
            if s != active_str && st.bow.hamiltonian_energy_j() > 0.0 {
                if !lossless {
                    extra_diss += st.bow.hamiltonian_energy_j();
                }
                st.bow.reset();
            }
            st.bowed_bank.predict_midpoint_simd(dt_sub);
        }
        corpus.shell_bank.predict_midpoint_simd(dt_sub);

        let v_plates_n = corpus
            .shell_bank
            .current_port_displacement(&corpus.cavity_area_acc);
        let p_cav_0 = corpus.cavity.k_air * (corpus.cavity.q_h - v_plates_n);
        let r_h_eff = if lossless { 0.0 } else { corpus.cavity.r_h };

        let mut y_base = [[0.0_f64; BOWED_SCHUR_PORTS]; BOWED_SCHUR_PORTS];
        let mut w0_base = [0.0_f64; BOWED_SCHUR_PORTS];
        self.assemble_base_system(
            strings,
            beta_scales,
            active_str,
            corpus,
            p_cav_0,
            dt_sub,
            &mut y_base,
            &mut w0_base,
        );

        let lin = self.solve_10port(
            &strings[active_str].bow,
            active_str,
            corpus.cavity.k_air,
            r_h_eff,
            c_bridge,
            &y_base,
            &w0_base,
            dt_sub,
        );

        let (ext_work, bow_str_diss) = commit_bow_and_vertical_strings(
            &self.ws,
            strings,
            beta_scales,
            active_str,
            &lin,
            dt_sub,
            lossless,
        );
        let (body_cav_diss, u_h_mid) =
            commit_corpus_and_cavity(&self.ws, corpus, p_cav_0, r_h_eff, dt_sub);

        BowedSchurTelemetry {
            external_work_j: ext_work,
            dissipated_j: extra_diss + bow_str_diss + body_cav_diss,
            cavity_flow_m3_s: u_h_mid,
        }
    }

    /// Exact zero-work 5-port conservative midpoint bridge-slope coupling between all 4
    /// horizontal string polarizations (`horiz_bank.q`) and `corpus.shell_bank.p` (`bridge_h_acc`).
    pub fn couple_horiz_bridge_slope_kick(
        &mut self,
        strings: &mut [BowedString],
        beta_scales: [f64; NUM_BOWED_STRINGS],
        corpus: &mut BowedCorpus,
        c_horiz: f64,
        dt: f64,
    ) {
        if c_horiz <= 0.0 {
            return;
        }
        self.ws.clear(HORIZ_SCHUR_PORTS);
        for s in 0..NUM_BOWED_STRINGS {
            let st = &strings[s];
            let scale = beta_scales[s];
            let mut f0 = 0.0_f64;
            let mut y_s = 0.0_f64;
            let n = HORIZ_MODES.min(st.horiz_bank.padded_len);
            for k in 0..n {
                if st.horiz_bank.omega_prewarped[k] > 0.0 {
                    let b = st.bridge_h_beta[k] * scale;
                    f0 += b * st.horiz_bank.q[k];
                    y_s += b * b;
                }
            }
            self.ws.w0[s] = f0;
            self.ws.y_port[s][s] = y_s;
            self.ws.add_skew_coupling(4, s, c_horiz);
        }
        let cn = corpus.shell_bank.padded_len;
        let mut v_b0 = 0.0_f64;
        let mut y_b = 0.0_f64;
        for m in 0..cn {
            if corpus.shell_bank.omega_prewarped[m] > 0.0 {
                let phi = corpus.bridge_h_acc.phi[m];
                v_b0 += phi * corpus.shell_bank.p[m];
                y_b += phi * phi;
            }
        }
        self.ws.w0[4] = v_b0;
        self.ws.y_port[4][4] = y_b;
        if y_b <= 0.0 {
            return;
        }

        DiracJunction::solve_schur_ports(&mut self.ws, dt);

        for s in 0..NUM_BOWED_STRINGS {
            let lam_s = self.ws.lambda[s];
            if lam_s != 0.0 {
                let st = &mut strings[s];
                let scale = beta_scales[s] * dt * lam_s;
                let n = HORIZ_MODES.min(st.horiz_bank.padded_len);
                for k in 0..n {
                    if st.horiz_bank.omega_prewarped[k] > 0.0 {
                        st.horiz_bank.q[k] += scale * st.bridge_h_beta[k];
                    }
                }
            }
        }
        let lam_b = self.ws.lambda[4];
        if lam_b != 0.0 {
            let dt_lam = dt * lam_b;
            for m in 0..cn {
                if corpus.shell_bank.omega_prewarped[m] > 0.0 {
                    corpus.shell_bank.p[m] += dt_lam * corpus.bridge_h_acc.phi[m];
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_base_system(
        &self,
        strings: &[BowedString],
        beta_scales: [f64; NUM_BOWED_STRINGS],
        active_str: usize,
        corpus: &BowedCorpus,
        p_cav_0: f64,
        dt_sub: f64,
        y: &mut [[f64; BOWED_SCHUR_PORTS]; BOWED_SCHUR_PORTS],
        w0: &mut [f64; BOWED_SCHUR_PORTS],
    ) {
        let h = 0.5 * dt_sub;
        let s_act = &strings[active_str];
        let br_act = 3 + active_str;
        for i in 0..BOW_RIBBON_PTS {
            w0[i] = s_act.bowed_bank.gather_port_velocity(&s_act.bow_accesses[i]);
            y[i][..BOW_RIBBON_PTS].copy_from_slice(&self.str_bow_y[active_str][i]);
            let cross = self.str_cross_y[active_str][i];
            y[br_act][i] = cross;
            y[i][br_act] = -cross;
        }
        for s in 0..NUM_BOWED_STRINGS {
            w0[3 + s] = gather_bridge_slope(
                self.simd_level,
                &strings[s].bowed_bank,
                &strings[s].bridge_v_beta,
                beta_scales[s],
            );
            y[3 + s][3 + s] = self.str_br_y[s];
        }
        y[7][7] = self.corp_y2[0][0];
        y[7][8] = self.corp_y2[0][1];
        y[8][7] = self.corp_y2[1][0];
        y[8][8] = self.corp_y2[1][1];

        let v_corp_br = corpus.shell_bank.gather_port_velocity(&corpus.bridge_v_acc);
        let u_plates = corpus
            .shell_bank
            .gather_port_velocity(&corpus.cavity_area_acc);
        w0[7] = v_corp_br + h * y[7][8] * p_cav_0;
        w0[8] = u_plates + h * y[8][8] * p_cav_0;

        let inv_mh = 1.0 / corpus.cavity.mass_h;
        y[9][9] = inv_mh;
        w0[9] = (corpus.cavity.p_h - h * p_cav_0) * inv_mh;
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_10port(
        &mut self,
        bow: &ElastoPlasticBowRibbon,
        active_str: usize,
        k_air: f64,
        r_h_eff: f64,
        c_bridge: f64,
        y_base: &[[f64; BOWED_SCHUR_PORTS]; BOWED_SCHUR_PORTS],
        w0_base: &[f64; BOWED_SCHUR_PORTS],
        dt_sub: f64,
    ) -> BowLinearization {
        let h = 0.5 * dt_sub;
        let br_act = 3 + active_str;
        let mut v_rel_pred = self.last_v_rel;
        if bow.bow_force_n <= 1e-12 {
            for j in 0..BOW_RIBBON_PTS {
                v_rel_pred[j] = bow.bow_vel_m_s - w0_base[j];
            }
        }
        let mut lin = BowLinearization::zero();
        if bow.bow_force_n > 1e-12 {
            predict_bow_3x3(bow, y_base, w0_base, dt_sub, &mut v_rel_pred, &mut lin);
        }
        let z_air = h * k_air;
        let passes = 1 + bow.refinement_iters.min(2);
        for _ in 0..passes {
            bow.evaluate_passive_port_full(
                &v_rel_pred,
                dt_sub,
                &mut lin.z_bow,
                &mut lin.f_mem,
                &mut lin.gamma,
                &mut lin.sigma1,
            );
            self.ws.clear(BOWED_SCHUR_PORTS);
            for i in 0..BOWED_SCHUR_PORTS {
                self.ws.w0[i] = w0_base[i];
                self.ws.y_port[i][..BOWED_SCHUR_PORTS].copy_from_slice(&y_base[i]);
            }
            let mut f_drive = [0.0_f64; BOW_RIBBON_PTS];
            for m in 0..BOW_RIBBON_PTS {
                f_drive[m] = lin.z_bow[m] * bow.bow_vel_m_s + lin.f_mem[m];
                self.ws.add_passive_impedance(m, lin.z_bow[m]);
            }
            for i in [0_usize, 1, 2, br_act] {
                let shift = y_base[i][0] * f_drive[0]
                    + y_base[i][1] * f_drive[1]
                    + y_base[i][2] * f_drive[2];
                self.ws.w0[i] += h * shift;
            }
            for s in 0..NUM_BOWED_STRINGS {
                self.ws.add_skew_coupling(7, 3 + s, c_bridge);
            }
            add_symmetric_pair_impedance(&mut self.ws, 8, 9, z_air);
            self.ws.add_passive_impedance(9, r_h_eff);

            DiracJunction::solve_schur_ports(&mut self.ws, dt_sub);
            for j in 0..BOW_RIBBON_PTS {
                v_rel_pred[j] = bow.bow_vel_m_s - self.ws.w_sol[j];
            }
        }
        self.last_v_rel = v_rel_pred;
        lin
    }
}

#[inline]
fn add_symmetric_pair_impedance(ws: &mut SchurPortWorkspace, i: usize, j: usize, z: f64) {
    let zp = z.max(0.0);
    ws.k_port[i][i] -= zp;
    ws.k_port[j][j] -= zp;
    ws.k_port[i][j] += zp;
    ws.k_port[j][i] += zp;
}

/// Fast 3-iteration 3x3 bow-string pre-predictor converging Dupont `v_rel_pred`.
fn predict_bow_3x3(
    bow: &ElastoPlasticBowRibbon,
    y_base: &[[f64; BOWED_SCHUR_PORTS]; BOWED_SCHUR_PORTS],
    w0_base: &[f64; BOWED_SCHUR_PORTS],
    dt: f64,
    v_rel_pred: &mut [f64; MAX_RIBBON_POINTS],
    lin: &mut BowLinearization,
) {
    let h = 0.5 * dt;
    for _ in 0..3 {
        bow.evaluate_passive_port_full(
            v_rel_pred,
            dt,
            &mut lin.z_bow,
            &mut lin.f_mem,
            &mut lin.gamma,
            &mut lin.sigma1,
        );
        let mut a3 = [[0.0_f64; 3]; 3];
        let mut b3 = [0.0_f64; 3];
        for i in 0..3 {
            let mut shift = 0.0;
            for j in 0..3 {
                let yij = y_base[i][j];
                shift += yij * (lin.z_bow[j] * bow.bow_vel_m_s + lin.f_mem[j]);
                a3[i][j] = (if i == j { 1.0 } else { 0.0 }) + h * yij * lin.z_bow[j];
            }
            b3[i] = w0_base[i] + h * shift;
        }
        let w_pred = solve_3x3(a3, b3);
        for j in 0..3 {
            v_rel_pred[j] = bow.bow_vel_m_s - w_pred[j];
        }
    }
}

/// Gathers exact bridge-slope effort `scale * sum_k beta_k * q_mid_k` via SIMD.
#[inline]
pub(crate) fn gather_bridge_slope(level: Level, bank: &ModalBank, beta: &[f64], scale: f64) -> f64 {
    let n = TRANS_MODES.min(bank.padded_len).min(beta.len());
    dot_f64(level, &beta[..n], &bank.q_mid[..n]) * scale
}

/// Exact bridge-slope diagonal port mobility for string `bank`.
#[inline]
pub(crate) fn bridge_slope_mobility(bank: &ModalBank, beta: &[f64], scale: f64, dt: f64) -> f64 {
    let mut sum = 0.0_f64;
    for k in 0..TRANS_MODES.min(bank.padded_len).min(beta.len()) {
        if bank.omega_prewarped[k] > 0.0 {
            let b = beta[k] * scale;
            sum += b * b * (1.0 + dt * bank.sigma_eff[k]) * bank.inv_mid_denom[k];
        }
    }
    sum
}

/// Exact cross-mobility between bridge-slope effort (`q_mid`) and bow velocity access (`p_mid`).
#[inline]
pub(crate) fn slope_velocity_cross(
    bank: &ModalBank,
    beta: &[f64],
    scale: f64,
    bow_phi: &[f64],
    h: f64,
) -> f64 {
    let mut sum = 0.0_f64;
    for k in 0..TRANS_MODES.min(bank.padded_len).min(beta.len()) {
        let w = bank.omega_prewarped[k];
        if w > 0.0 {
            sum += (beta[k] * scale) * bow_phi[k] * (h * w) * bank.inv_mid_denom[k];
        }
    }
    sum
}

/// Scatters bridge velocity reaction `lam_str` through exact bridge-slope adjoint into `(q_mid, p_mid)`.
#[inline]
pub(crate) fn scatter_bridge_slope(
    bank: &mut ModalBank,
    beta: &[f64],
    scale: f64,
    lam_str: f64,
    dt: f64,
) {
    if lam_str == 0.0 {
        return;
    }
    let h = 0.5 * dt;
    let h_v_scale = h * lam_str * scale;
    for k in 0..TRANS_MODES.min(bank.padded_len).min(beta.len()) {
        let w = bank.omega_prewarped[k];
        if w > 0.0 {
            let d_sig = 1.0 + dt * bank.sigma_eff[k];
            let sc = h_v_scale * beta[k] * bank.inv_mid_denom[k];
            bank.q_mid[k] += d_sig * sc;
            bank.p_mid[k] -= (h * w) * sc;
        }
    }
}

fn commit_bow_and_vertical_strings(
    ws: &SchurPortWorkspace,
    strings: &mut [BowedString],
    beta_scales: [f64; NUM_BOWED_STRINGS],
    active_str: usize,
    lin: &BowLinearization,
    dt_sub: f64,
    lossless: bool,
) -> (f64, f64) {
    let w = ws.w_sol;
    let lam = ws.lambda;
    let mut ext_work = 0.0_f64;
    let mut diss = 0.0_f64;

    {
        let st = &mut strings[active_str];
        let mut v_rel_mid = [0.0_f64; MAX_RIBBON_POINTS];
        let mut f_bow = [0.0_f64; BOW_RIBBON_PTS];
        for j in 0..BOW_RIBBON_PTS {
            v_rel_mid[j] = st.bow.bow_vel_m_s - w[j];
            f_bow[j] = lin.z_bow[j] * v_rel_mid[j] + lin.f_mem[j];
        }
        let z_old = st.bow.z;
        if st.bow.bow_force_n <= 1e-12 {
            if !lossless {
                diss += st.bow.hamiltonian_energy_j();
                st.bow.reset();
            }
            st.bow.steps_executed += 1;
        } else {
            st.bow.commit_bristles(&v_rel_mid, &lin.gamma, dt_sub);
            st.bow.steps_executed += 1;
            let sigma2_eff = if lossless { 0.0 } else { st.bow.sigma_2 };
            for j in 0..BOW_RIBBON_PTS {
                ext_work += dt_sub * f_bow[j] * st.bow.bow_vel_m_s;
                let z_mid = 0.5 * (st.bow.z[j] + z_old[j]);
                let dz_dt = (st.bow.z[j] - z_old[j]) / dt_sub;
                let d_j = lin.sigma1[j] * (dz_dt + 0.5 * lin.gamma[j] * z_mid).powi(2)
                    + lin.gamma[j]
                        * (st.bow.sigma_0 - 0.25 * lin.sigma1[j] * lin.gamma[j]).max(0.0)
                        * z_mid
                        * z_mid
                    + sigma2_eff * v_rel_mid[j] * v_rel_mid[j];
                diss += dt_sub * d_j;
                st.bowed_bank
                    .scatter_midpoint_simd(&st.bow_accesses[j], f_bow[j], dt_sub);
            }
        }
    }

    for s in 0..NUM_BOWED_STRINGS {
        let st = &mut strings[s];
        scatter_bridge_slope(
            &mut st.bowed_bank,
            &st.bridge_v_beta,
            beta_scales[s],
            lam[3 + s],
            dt_sub,
        );
        diss += st.bowed_bank.midpoint_dissipation_j(dt_sub);
        st.bowed_bank.reflect_state_simd();
    }

    (ext_work, diss)
}

fn commit_corpus_and_cavity(
    ws: &SchurPortWorkspace,
    corpus: &mut BowedCorpus,
    p_cav_0: f64,
    r_h_eff: f64,
    dt_sub: f64,
) -> (f64, f64) {
    let h = 0.5 * dt_sub;
    let w = ws.w_sol;
    let lam = ws.lambda;
    let p_cav_mid = p_cav_0 + (h * corpus.cavity.k_air) * (w[9] - w[8]);

    corpus
        .shell_bank
        .scatter_midpoint_simd(&corpus.bridge_v_acc, lam[7], dt_sub);
    corpus
        .shell_bank
        .scatter_midpoint_simd(&corpus.cavity_area_acc, p_cav_mid, dt_sub);
    let mut diss = corpus.shell_bank.midpoint_dissipation_j(dt_sub);
    corpus.shell_bank.reflect_state_simd();

    corpus.cavity.p_h = 2.0 * corpus.cavity.mass_h * w[9] - corpus.cavity.p_h;
    corpus.cavity.q_h += dt_sub * w[9];
    corpus.cavity.steps_executed += 1;
    diss += dt_sub * r_h_eff * w[9] * w[9];

    (diss, w[9])
}

#[inline]
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
    for col in 0..3 {
        let diag = a[col][col];
        if diag.abs() <= 1e-30 {
            continue;
        }
        let inv = 1.0 / diag;
        for r in (col + 1)..3 {
            let f = a[r][col] * inv;
            for c in (col + 1)..3 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0_f64; 3];
    for i in (0..3).rev() {
        let mut s = b[i];
        for c in (i + 1)..3 {
            s -= a[i][c] * x[c];
        }
        x[i] = if a[i][i].abs() > 1e-30 {
            s / a[i][i]
        } else {
            0.0
        };
    }
    x
}
