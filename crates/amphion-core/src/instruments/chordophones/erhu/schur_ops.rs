//! Low-level Schur bow pre-predictor and string/bow commit helpers for [`super::Erhu`].
//!
//! All `bridge_slope` (`q_k`) Schur port operations and symmetric pair impedances delegate
//! directly to [`crate::phs::ModalBank`] and [`crate::phs::SchurPortWorkspace`].

use super::geometry::BuiltString;
use super::params::STRING_TRANS_MODES;
use crate::phs::{ElastoPlasticBowRibbon, SchurPortWorkspace, exciter::MAX_RIBBON_POINTS};

/// Monolithic Schur port count (`0..3` bow, `3..5` strings, `5..7` bridge, `7..10,11` skin, `10` cavity, `12` SAV, `13` felt footprint, `14..=15` afterlengths).
pub const ERHU_SCHUR_PORTS: usize = 16;

/// Passive damping tuple `(R_b_perp, R_b_rock, R_felt_per_string, R_helmholtz)`.
#[derive(Clone, Copy)]
pub(super) struct StepDamping {
    pub rb_p: f64,
    pub rb_r: f64,
    pub rp_p: f64,
    pub rh_eff: f64,
}

/// Converged 3-point Dupont elasto-plastic bow linearization evaluated at the midpoint.
pub(super) struct BowLinearization {
    pub z_bow: [f64; MAX_RIBBON_POINTS],
    pub f_mem: [f64; MAX_RIBBON_POINTS],
    pub gamma: [f64; MAX_RIBBON_POINTS],
    pub sigma1: [f64; MAX_RIBBON_POINTS],
}

impl BowLinearization {
    pub fn zero() -> Self {
        Self {
            z_bow: [0.0; MAX_RIBBON_POINTS],
            f_mem: [0.0; MAX_RIBBON_POINTS],
            gamma: [0.0; MAX_RIBBON_POINTS],
            sigma1: [0.0; MAX_RIBBON_POINTS],
        }
    }
}

/// Fast 3-iteration 3x3 bow-string pre-predictor (~20 ns) converging Dupont `v_rel_pred`.
pub(super) fn predict_bow_3x3(
    bow: &ElastoPlasticBowRibbon,
    y_base: &[[f64; ERHU_SCHUR_PORTS]; ERHU_SCHUR_PORTS],
    w0_base: &[f64; ERHU_SCHUR_PORTS],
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

/// Solves a small well-conditioned 3x3 linear system `a * x = b` via Gaussian elimination.
#[inline]
pub(super) fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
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

/// Commits bow bristles, computes exact Theorem-2 work/dissipation, and scatters/reflects strings.
#[allow(clippy::too_many_arguments)]
pub(super) fn commit_bow_and_strings(
    ws: &SchurPortWorkspace,
    strings: &mut [BuiltString; 2],
    beta_scales: [f64; 2],
    active_str: usize,
    bow: &mut ElastoPlasticBowRibbon,
    lin: &BowLinearization,
    dt: f64,
    lossless: bool,
) -> (f64, f64, f64, f64) {
    let w = ws.w_sol;
    let lam = ws.lambda;
    let mut v_rel_mid = [0.0_f64; MAX_RIBBON_POINTS];
    let mut f_bow = [0.0_f64; 3];
    for j in 0..3 {
        v_rel_mid[j] = bow.bow_vel_m_s - w[j];
        f_bow[j] = lin.z_bow[j] * v_rel_mid[j] + lin.f_mem[j];
    }
    let z_old = bow.z;
    let mut diss = 0.0_f64;
    let mut ext_work = 0.0_f64;
    if bow.bow_force_n <= 1e-12 {
        // Lifted horsehair out of string contact: do not integrate bristles in empty air.
        // In dissipative mode, relax any residual bristle deflection passively with exact energy ledger.
        if !lossless {
            diss += bow.bristle_energy_j();
            bow.reset_bristles();
        }
        bow.steps_executed += 1;
    } else {
        bow.commit_bristles(&v_rel_mid, &lin.gamma, dt);
        bow.steps_executed += 1;
        let sigma2_eff = if lossless {
            0.0
        } else {
            bow.effective_sigma_2()
        };
        for j in 0..3 {
            ext_work += dt * f_bow[j] * bow.bow_vel_m_s;
            let z_mid = 0.5 * (bow.z[j] + z_old[j]);
            let dz_dt = (bow.z[j] - z_old[j]) / dt;
            let d_j = lin.sigma1[j] * (dz_dt + 0.5 * lin.gamma[j] * z_mid).powi(2)
                + lin.gamma[j]
                    * (bow.sigma_0 - 0.25 * lin.sigma1[j] * lin.gamma[j]).max(0.0)
                    * z_mid
                    * z_mid
                + sigma2_eff * v_rel_mid[j] * v_rel_mid[j];
            diss += dt * d_j;
            strings[active_str].bank.scatter_midpoint_simd(
                &strings[active_str].bow_accesses[j],
                f_bow[j],
                dt,
            );
        }
    }
    // Integrate along the same length of hair through lifted bows and reversals.
    // The heat input is the work dissipated at loaded contacts alone.
    let friction_heat = if bow.bow_force_n > 1e-12 { diss } else { 0. };
    let mut v_hair = bow.bow_vel_m_s;
    if bow.hair_compliant_enabled() {
        let (z_h, r_h) = bow.hair_schur_parameters(dt);
        v_hair = (r_h - f_bow.iter().sum::<f64>()) / z_h;
        let (work, loss) = bow.commit_compliant_hair(v_hair, dt);
        ext_work = work;
        diss += loss;
    }
    let f_long = bow.advance_spatial_and_rosin_long(v_hair, &v_rel_mid, dt);
    for s in 0..2 {
        strings[s].bank.scatter_bridge_slope(
            &strings[s].bridge_beta[..STRING_TRANS_MODES],
            beta_scales[s],
            lam[3 + s],
            dt,
        );
        let st = &mut strings[s];
        diss += st.finger.commit(&mut st.bank, beta_scales[s], dt);
        diss += strings[s].bank.midpoint_dissipation_j(dt);
        strings[s].bank.reflect_state_simd();
    }
    (ext_work, diss, friction_heat, f_long)
}
