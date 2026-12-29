//! Multi-slot curved wool-crown Itoh-Abe hammer-string contact solver delegating the
//! C2 quintic felt potential law to [`crate::phs::HammerAction2Dof::eval_felt_u_du`].

use super::super::piano_spec::{MAX_PARTIALS, PianoPhysicalSpec};
use super::super::string_scale::{HammerShankStepMatrix, KeyScale};
use super::{KeyVoice, KeyboardMacroMods};
use crate::phs::exciter::CROWN_QUAD_PTS;
use crate::phs::{ModalBank, PrimitiveUsageCounters};

const MAX_CONTACT_PTS: usize = 3 * CROWN_QUAD_PTS;

struct CrownPredictions {
    d_minus: [[f64; CROWN_QUAD_PTS]; 3],
    d_free: [[f64; CROWN_QUAD_PTS]; 3],
    u_minus: [[f64; CROWN_QUAD_PTS]; 3],
    any_contact: bool,
}

struct ContactSystem {
    act: [(usize, usize); MAX_CONTACT_PTS],
    n_c: usize,
    c_mat: [[f64; MAX_CONTACT_PTS]; MAX_CONTACT_PTS],
    d_sol: [f64; MAX_CONTACT_PTS],
}

impl KeyVoice {
    pub(crate) fn compute_unison_felt_energy(&self, sc: &KeyScale) -> f64 {
        let h = self.hammer_ref();
        let inv_sqrt_m = 1.0 / sc.sqrt_m_single;
        let mut felt_e = 0.0_f64;
        for (m, &sm) in self.strike_mask.iter().enumerate().take(sc.n_slots) {
            if sm <= 1.0e-5 {
                continue;
            }
            for q in 0..CROWN_QUAD_PTS {
                let mut w_q = 0.0_f64;
                for k in 0..sc.n_partials {
                    w_q += sc.part_shape_hq[q][k]
                        * (self.slots[m].q[k] * inv_sqrt_m / sc.part_omega0[k]);
                }
                let delta = (sm * (h.head_u - w_q) - sc.crown_profile_m[q]).max(0.0);
                if delta > 0.0 {
                    let (u_val, _, _) = h.eval_felt_u_du(
                        delta,
                        self.felt_r_fast[m][q],
                        self.felt_r_slow[m][q],
                        sc.crown_weights[q],
                    );
                    felt_e += u_val;
                }
            }
        }
        felt_e
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_contact(
        &mut self,
        sc: &KeyScale,
        spec: &PianoPhysicalSpec,
        core_board: &mut ModalBank,
        dt: f64,
        lossless: bool,
        mods: &KeyboardMacroMods,
        counters: &mut PrimitiveUsageCounters,
    ) -> (f64, f64) {
        let n_sub = spec.solver.hammer_substeps.max(2);
        let sub_dt = dt / n_sub as f64;
        let hs = if lossless {
            &sc.hs_lossless
        } else {
            &sc.hs_dissip
        };
        let inv_d = if lossless {
            &sc.contact_part_inv_d_lossless
        } else {
            &sc.contact_part_inv_d
        };
        let comp_g = if lossless {
            &sc.contact_comp_g_lossless
        } else {
            &sc.contact_comp_g
        };
        for _ in 0..n_sub {
            self.step_contact_substep(sc, hs, inv_d, comp_g, sub_dt, lossless);
        }
        let (fv, fh) = self.couple_bridge_ports(sc, core_board, sc.n_partials, dt, counters);
        self.contact_age += 1;
        let (strain, max_comp) = self.eval_contact_strain_and_gap(sc);
        if !lossless {
            self.psi_sav = sc.sav_sqrt_eal * mods.sav_scale * strain;
        }
        let felt_e = self.compute_unison_felt_energy(sc);
        self.hammer_mut().last_felt_energy_j = felt_e;
        let separated = self.contact_age >= 3 && max_comp <= 0.0 && self.hammer_ref().head_v <= 0.0;
        let timed_out = !lossless && self.contact_age > (0.0085 / dt) as usize;
        if separated || timed_out {
            self.in_contact = false;
            self.active_partials = sc.n_partials;
            let h = self.hammer_mut();
            h.last_felt_energy_j = 0.0;
            h.active = false;
            if !lossless {
                h.reset();
            }
        }
        (fv, fh)
    }

    fn step_contact_substep(
        &mut self,
        sc: &KeyScale,
        hs: &HammerShankStepMatrix,
        inv_d: &[f64; MAX_PARTIALS],
        comp_g: &[[f64; CROWN_QUAD_PTS]; CROWN_QUAD_PTS],
        sub_dt: f64,
        lossless: bool,
    ) {
        self.hammer_mut().steps_executed += 1;
        let h_cur = self.hammer_ref();
        let hs0 = [h_cur.head_u, h_cur.head_v, h_cur.shank_u, h_cur.shank_v];
        let mut hs_free = [0.0_f64; 4];
        for r in 0..4 {
            hs_free[r] = (0..4).map(|c| hs.mat[r][c] * hs0[c]).sum();
        }
        let mut p_free_mid = [[0.0_f64; MAX_PARTIALS]; 3];
        let mut q_free_plus = [[0.0_f64; MAX_PARTIALS]; 3];
        for k in 0..sc.n_partials {
            let wk = sc.part_omega0[k];
            let id = inv_d[k];
            for m in 0..sc.n_slots {
                let pm = (2.0 * self.slots[m].p[k] - sub_dt * wk * self.slots[m].q[k]) * id;
                p_free_mid[m][k] = pm;
                q_free_plus[m][k] = self.slots[m].q[k] + sub_dt * wk * pm;
            }
        }
        let pred = self.predict_crown_gaps(sc, &q_free_plus, hs0[0], hs_free[0]);
        if !pred.any_contact {
            let h = self.hammer_mut();
            (h.head_u, h.head_v, h.shank_u, h.shank_v) =
                (hs_free[0], hs_free[1], hs_free[2], hs_free[3]);
            for m in 0..sc.n_slots {
                for k in 0..sc.n_partials {
                    self.slots[m].q[k] = q_free_plus[m][k];
                    self.slots[m].p[k] = 2.0 * p_free_mid[m][k] - self.slots[m].p[k];
                }
            }
            return;
        }
        let (f_mq, f_head_sum) = self.solve_unison_itoh_abe(sc, hs.c_uh, comp_g, &pred);
        let h = self.hammer_mut();
        h.head_u = hs_free[0] - hs.c_uh * f_head_sum;
        h.head_v = hs_free[1] - hs.c_vh * f_head_sum;
        h.shank_u = hs_free[2] - hs.c_us * f_head_sum;
        h.shank_v = hs_free[3] - hs.c_vs * f_head_sum;
        let inv_sqrt_m = 1.0 / sc.sqrt_m_single;
        for k in 0..sc.n_partials {
            let wk = sc.part_omega0[k];
            let scale_k = sub_dt * inv_d[k] * inv_sqrt_m;
            for (m, &sm) in self.strike_mask.iter().enumerate().take(sc.n_slots) {
                let mut phi_f = 0.0_f64;
                if sm > 1.0e-5 {
                    for q in 0..CROWN_QUAD_PTS {
                        phi_f += sc.part_shape_hq[q][k] * (sm * f_mq[m][q]);
                    }
                }
                let pm = p_free_mid[m][k] + scale_k * phi_f;
                self.slots[m].q[k] += sub_dt * wk * pm;
                self.slots[m].p[k] = 2.0 * pm - self.slots[m].p[k];
            }
        }
        if !lossless {
            self.update_felt_memory(sc, sub_dt);
        }
    }

    fn predict_crown_gaps(
        &self,
        sc: &KeyScale,
        q_free_plus: &[[f64; MAX_PARTIALS]; 3],
        head_u0: f64,
        head_u_free: f64,
    ) -> CrownPredictions {
        let h = self.hammer_ref();
        let inv_sqrt_m = 1.0 / sc.sqrt_m_single;
        let mut pred = CrownPredictions {
            d_minus: [[0.0; CROWN_QUAD_PTS]; 3],
            d_free: [[0.0; CROWN_QUAD_PTS]; 3],
            u_minus: [[0.0; CROWN_QUAD_PTS]; 3],
            any_contact: false,
        };
        for (m, &sm) in self.strike_mask.iter().enumerate().take(sc.n_slots) {
            if sm <= 1.0e-5 {
                continue;
            }
            for q in 0..CROWN_QUAD_PTS {
                let (mut wm0, mut wmf) = (0.0, 0.0);
                for k in 0..sc.n_partials {
                    let s = sc.part_shape_hq[q][k] * inv_sqrt_m / sc.part_omega0[k];
                    wm0 += s * self.slots[m].q[k];
                    wmf += s * q_free_plus[m][k];
                }
                let dm = sm * (head_u0 - wm0) - sc.crown_profile_m[q];
                let df = sm * (head_u_free - wmf) - sc.crown_profile_m[q];
                pred.d_minus[m][q] = dm;
                pred.d_free[m][q] = df;
                pred.u_minus[m][q] = h
                    .eval_felt_u_du(
                        dm,
                        self.felt_r_fast[m][q],
                        self.felt_r_slow[m][q],
                        sc.crown_weights[q],
                    )
                    .0;
                if dm > -1.0e-8 || df > 0.0 {
                    pred.any_contact = true;
                }
            }
        }
        pred
    }

    fn build_contact_system(
        &self,
        sc: &KeyScale,
        c_uh: f64,
        comp_g: &[[f64; CROWN_QUAD_PTS]; CROWN_QUAD_PTS],
        pred: &CrownPredictions,
    ) -> ContactSystem {
        let mut sys = ContactSystem {
            act: [(0, 0); MAX_CONTACT_PTS],
            n_c: 0,
            c_mat: [[0.0; MAX_CONTACT_PTS]; MAX_CONTACT_PTS],
            d_sol: [0.0; MAX_CONTACT_PTS],
        };
        for (m, &sm) in self.strike_mask.iter().enumerate().take(sc.n_slots) {
            if sm > 1.0e-5 {
                for q in 0..CROWN_QUAD_PTS {
                    sys.act[sys.n_c] = (m, q);
                    sys.n_c += 1;
                }
            }
        }
        for ia in 0..sys.n_c {
            let (ma, qa) = sys.act[ia];
            let sma = self.strike_mask[ma];
            sys.d_sol[ia] = pred.d_free[ma][qa].min(pred.d_minus[ma][qa].max(0.0) + 2.5e-5);
            for ib in 0..sys.n_c {
                let (mb, qb) = sys.act[ib];
                let smb = self.strike_mask[mb];
                sys.c_mat[ia][ib] =
                    sma * smb * (c_uh + if ma == mb { comp_g[qa][qb] } else { 0.0 });
            }
        }
        sys
    }

    fn eval_itoh_abe_secant(
        &self,
        sc: &KeyScale,
        pred: &CrownPredictions,
        m: usize,
        q: usize,
        dp: f64,
    ) -> (f64, f64) {
        let h = self.hammer_ref();
        let dm = pred.d_minus[m][q];
        let (up, dup, d2up) = h.eval_felt_u_du(
            dp,
            self.felt_r_fast[m][q],
            self.felt_r_slow[m][q],
            sc.crown_weights[q],
        );
        let diff = dp - dm;
        if diff.abs() > 1.0e-12 {
            let fs = (up - pred.u_minus[m][q]) / diff;
            (fs, ((dup - fs) / diff).max(0.0))
        } else {
            (dup, d2up.max(0.0))
        }
    }

    fn solve_unison_itoh_abe(
        &self,
        sc: &KeyScale,
        c_uh: f64,
        comp_g: &[[f64; CROWN_QUAD_PTS]; CROWN_QUAD_PTS],
        pred: &CrownPredictions,
    ) -> ([[f64; CROWN_QUAD_PTS]; 3], f64) {
        let mut sys = self.build_contact_system(sc, c_uh, comp_g, pred);
        let mut f_sol = [0.0_f64; MAX_CONTACT_PTS];
        let mut df_dd = [0.0_f64; MAX_CONTACT_PTS];
        for _ in 0..80 {
            for ia in 0..sys.n_c {
                let (m, q) = sys.act[ia];
                (f_sol[ia], df_dd[ia]) = self.eval_itoh_abe_secant(sc, pred, m, q, sys.d_sol[ia]);
            }
            let (mut res, mut max_err, mut nrm0) = ([0.0_f64; MAX_CONTACT_PTS], 0.0_f64, 0.0_f64);
            for ia in 0..sys.n_c {
                let (ma, qa) = sys.act[ia];
                let cf: f64 = (0..sys.n_c).map(|ib| sys.c_mat[ia][ib] * f_sol[ib]).sum();
                res[ia] = sys.d_sol[ia] + cf - pred.d_free[ma][qa];
                max_err = max_err.max(res[ia].abs());
                nrm0 += res[ia] * res[ia];
            }
            if max_err < 1.0e-13 {
                break;
            }
            let step_d = solve_small_jacobian(sys.n_c, &sys.c_mat, &df_dd, &res);
            self.apply_damped_newton_step(sc, pred, &mut sys, &mut f_sol, &step_d, nrm0);
        }
        let (mut f_mq, mut f_head_sum) = ([[0.0_f64; CROWN_QUAD_PTS]; 3], 0.0_f64);
        for ia in 0..sys.n_c {
            let (ma, qa) = sys.act[ia];
            let fs = self.eval_itoh_abe_secant(sc, pred, ma, qa, sys.d_sol[ia]).0;
            f_mq[ma][qa] = fs;
            f_head_sum += self.strike_mask[ma] * fs;
        }
        (f_mq, f_head_sum)
    }

    fn apply_damped_newton_step(
        &self,
        sc: &KeyScale,
        pred: &CrownPredictions,
        sys: &mut ContactSystem,
        f_sol: &mut [f64; MAX_CONTACT_PTS],
        step_d: &[f64; MAX_CONTACT_PTS],
        nrm0: f64,
    ) {
        let mut lam = 1.0_f64;
        for _ in 0..10 {
            let (mut cand_d, mut cand_f) = ([0.0; MAX_CONTACT_PTS], [0.0; MAX_CONTACT_PTS]);
            for ia in 0..sys.n_c {
                let (m, q) = sys.act[ia];
                cand_d[ia] = sys.d_sol[ia] - lam * step_d[ia];
                cand_f[ia] = self.eval_itoh_abe_secant(sc, pred, m, q, cand_d[ia]).0;
            }
            let mut nrm_c = 0.0_f64;
            for ia in 0..sys.n_c {
                let (ma, qa) = sys.act[ia];
                let cf: f64 = (0..sys.n_c).map(|ib| sys.c_mat[ia][ib] * cand_f[ib]).sum();
                let rc = cand_d[ia] + cf - pred.d_free[ma][qa];
                nrm_c += rc * rc;
            }
            if nrm_c.is_finite() && nrm_c < nrm0 {
                sys.d_sol[..sys.n_c].copy_from_slice(&cand_d[..sys.n_c]);
                f_sol[..sys.n_c].copy_from_slice(&cand_f[..sys.n_c]);
                return;
            }
            lam *= 0.5;
        }
        for ia in 0..sys.n_c {
            sys.d_sol[ia] -= 0.05 * step_d[ia];
        }
    }

    fn update_felt_memory(&mut self, sc: &KeyScale, sub_dt: f64) {
        let h = self.hammer_ref();
        let (head_u, inv_u_ref, q_exp) = (
            h.head_u,
            1.0 / h.felt_u_ref_m.max(1e-9),
            0.5 * (h.felt_p + 1.0),
        );
        let (af, as_) = (
            sub_dt / (2.0 * h.tau_fast_s.max(1e-6)),
            sub_dt / (2.0 * h.tau_slow_s.max(1e-5)),
        );
        let (df, ds) = (
            (-sub_dt / (4.0 * h.tau_fast_s.max(1e-6))).exp(),
            (-sub_dt / (4.0 * h.tau_slow_s.max(1e-5))).exp(),
        );
        let inv_sqrt_m = 1.0 / sc.sqrt_m_single;
        for (m, &sm) in self.strike_mask.iter().enumerate().take(sc.n_slots) {
            if sm <= 1.0e-5 {
                continue;
            }
            for q in 0..CROWN_QUAD_PTS {
                let mut wm = 0.0_f64;
                for k in 0..sc.n_partials {
                    wm += sc.part_shape_hq[q][k]
                        * (self.slots[m].q[k] * inv_sqrt_m / sc.part_omega0[k]);
                }
                let psi =
                    ((sm * (head_u - wm) - sc.crown_profile_m[q]).max(0.0) * inv_u_ref).powf(q_exp);
                let rf0 = self.felt_r_fast[m][q];
                self.felt_r_fast[m][q] = if psi > rf0 {
                    ((1.0 - af) * rf0 + 2.0 * af * psi) / (1.0 + af)
                } else {
                    psi.max(df * rf0)
                };
                let rs0 = self.felt_r_slow[m][q];
                self.felt_r_slow[m][q] = if psi > rs0 {
                    ((1.0 - as_) * rs0 + 2.0 * as_ * psi) / (1.0 + as_)
                } else {
                    psi.max(ds * rs0)
                };
            }
        }
    }

    fn eval_contact_strain_and_gap(&self, sc: &KeyScale) -> (f64, f64) {
        let inv_sqrt_m = 1.0 / sc.sqrt_m_single;
        let head_u = self.hammer_ref().head_u;
        let mut strain = 0.0_f64;
        for k in 0..sc.n_partials {
            let mut q_proj = 0.0_f64;
            for m in 0..sc.n_slots {
                q_proj += sc.pol_gamma[m] * self.slots[m].q[k];
            }
            let sl = sc.slope_k[k] * (q_proj * inv_sqrt_m / sc.part_omega0[k]);
            strain += 0.25 * sl * sl;
        }
        let mut max_comp = -1.0_f64;
        for (m, &sm) in self.strike_mask.iter().enumerate().take(sc.n_slots) {
            if sm > 1.0e-5 {
                for q in 0..CROWN_QUAD_PTS {
                    let mut wm = 0.0_f64;
                    for k in 0..sc.n_partials {
                        wm += sc.part_shape_hq[q][k]
                            * (self.slots[m].q[k] * inv_sqrt_m / sc.part_omega0[k]);
                    }
                    max_comp = max_comp.max(sm * (head_u - wm) - sc.crown_profile_m[q]);
                }
            }
        }
        (strain, max_comp)
    }
}

fn solve_small_jacobian(
    n: usize,
    c_mat: &[[f64; MAX_CONTACT_PTS]; MAX_CONTACT_PTS],
    df_dd: &[f64; MAX_CONTACT_PTS],
    res: &[f64; MAX_CONTACT_PTS],
) -> [f64; MAX_CONTACT_PTS] {
    let mut j = [[0.0_f64; MAX_CONTACT_PTS + 1]; MAX_CONTACT_PTS];
    for r in 0..n {
        for c in 0..n {
            j[r][c] = c_mat[r][c] * df_dd[c] + if r == c { 1.0 + 1.0e-15 } else { 0.0 };
        }
        j[r][n] = res[r];
    }
    for col in 0..n {
        let mut piv = col;
        for r in (col + 1)..n {
            if j[r][col].abs() > j[piv][col].abs() {
                piv = r;
            }
        }
        j.swap(col, piv);
        let div = j[col][col];
        if div.abs() <= 1.0e-18 {
            continue;
        }
        for val in &mut j[col][col..=n] {
            *val /= div;
        }
        for r in 0..n {
            if r != col {
                let f = j[r][col];
                for c in col..=n {
                    j[r][c] -= f * j[col][c];
                }
            }
        }
    }
    let mut out = [0.0_f64; MAX_CONTACT_PTS];
    for r in 0..n {
        out[r] = j[r][n];
    }
    out
}
