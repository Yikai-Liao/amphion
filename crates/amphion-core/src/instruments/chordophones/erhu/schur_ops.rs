//! Low-level SIMD-accelerated Schur port & bridge-slope coupling operators for [`super::Erhu`].

use super::geometry::BuiltString;
use super::params::STRING_TRANS_MODES;
use crate::math::simd::{dot_f64, scatter_midpoint_f64};
use crate::phs::{
    ElastoPlasticBowRibbon, ModalBank, SchurPortWorkspace, exciter::MAX_RIBBON_POINTS,
};
use fearless_simd::Level;

/// Monolithic Schur port count (`0..3` bow, `3..5` strings, `5..7` bridge, `7..10,11` skin, `10` cavity, `12` SAV).
pub const ERHU_SCHUR_PORTS: usize = 13;

/// Passive damping tuple `(R_b_perp, R_b_rock, R_pad_perp, R_pad_rock, R_helmholtz)`.
#[derive(Clone, Copy)]
pub(super) struct StepDamping {
    pub rb_p: f64,
    pub rb_r: f64,
    pub rp_p: f64,
    pub rp_r: f64,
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

/// Adds a symmetric passive series impedance `z >= 0` coupling ports `i` and `j`.
#[inline]
pub(super) fn add_symmetric_pair_impedance(
    ws: &mut SchurPortWorkspace,
    i: usize,
    j: usize,
    z: f64,
) {
    let zp = z.max(0.0);
    ws.k_port[i][i] -= zp;
    ws.k_port[j][j] -= zp;
    ws.k_port[i][j] += zp;
    ws.k_port[j][i] += zp;
}

/// Gathers the exact bridge-slope effort `scale * sum_k beta_k * q_mid_k` using SIMD.
#[inline]
pub(super) fn gather_bridge_slope(
    level: Level,
    bank: &ModalBank,
    beta: &[f64],
    scale: f64,
) -> f64 {
    let n = bank.padded_len.min(beta.len());
    dot_f64(level, &beta[..n], &bank.q_mid[..n]) * scale
}

/// Computes the exact bridge-slope diagonal port mobility for string `bank`.
#[inline]
pub(super) fn bridge_slope_mobility(bank: &ModalBank, beta: &[f64], scale: f64, dt: f64) -> f64 {
    let mut sum = 0.0_f64;
    for k in 0..STRING_TRANS_MODES.min(bank.padded_len) {
        if bank.omega_prewarped[k] > 0.0 {
            let b = beta[k] * scale;
            sum += b * b * (1.0 + dt * bank.sigma_eff[k]) * bank.inv_mid_denom[k];
        }
    }
    sum
}

/// Computes the exact cross-mobility between bridge-slope effort and bow velocity access `bow_phi`.
#[inline]
pub(super) fn slope_velocity_cross(
    bank: &ModalBank,
    beta: &[f64],
    scale: f64,
    bow_phi: &[f64],
    h: f64,
) -> f64 {
    let mut sum = 0.0_f64;
    for k in 0..STRING_TRANS_MODES.min(bank.padded_len) {
        let w = bank.omega_prewarped[k];
        if w > 0.0 {
            sum += (beta[k] * scale) * bow_phi[k] * (h * w) * bank.inv_mid_denom[k];
        }
    }
    sum
}

/// Scatters bridge velocity `v_br` through the exact bridge-slope adjoint into `(q_mid, p_mid)`.
#[inline]
pub(super) fn scatter_bridge_slope(
    bank: &mut ModalBank,
    beta: &[f64],
    scale: f64,
    v_br: f64,
    dt: f64,
) {
    if v_br == 0.0 {
        return;
    }
    let h = 0.5 * dt;
    let h_v_scale = h * v_br * scale;
    for k in 0..STRING_TRANS_MODES.min(bank.padded_len) {
        let w = bank.omega_prewarped[k];
        if w > 0.0 {
            let d_sig = 1.0 + dt * bank.sigma_eff[k];
            let sc = h_v_scale * beta[k] * bank.inv_mid_denom[k];
            bank.q_mid[k] += d_sig * sc;
            bank.p_mid[k] -= (h * w) * sc;
        }
    }
}

/// Scatters an arbitrary modal force vector `phi` into `bank`'s midpoint states using SIMD.
#[inline]
pub(super) fn scatter_raw_slice_simd(
    level: Level,
    bank: &mut ModalBank,
    phi: &[f64],
    force: f64,
    dt: f64,
) {
    if force == 0.0 {
        return;
    }
    let n = bank.padded_len.min(phi.len());
    scatter_midpoint_f64(
        level,
        dt,
        force,
        &bank.omega_prewarped[..n],
        &bank.inv_mid_denom[..n],
        &phi[..n],
        &mut bank.q_mid[..n],
        &mut bank.p_mid[..n],
    );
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
) -> (f64, f64) {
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
            diss += bow.hamiltonian_energy_j();
            bow.reset();
        }
        bow.steps_executed += 1;
    } else {
        bow.commit_bristles(&v_rel_mid, &lin.gamma, dt);
        bow.steps_executed += 1;
        let sigma2_eff = if lossless { 0.0 } else { bow.sigma_2 };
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
    for s in 0..2 {
        scatter_bridge_slope(
            &mut strings[s].bank,
            &strings[s].bridge_beta,
            beta_scales[s],
            lam[3 + s],
            dt,
        );
        diss += strings[s].bank.midpoint_dissipation_j(dt);
        strings[s].bank.reflect_state_simd();
    }
    (ext_work, diss)
}
