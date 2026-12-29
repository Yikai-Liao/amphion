//! Conservative SAV self-nonlinearities on [`ModalBank`]:
//! Kirchhoff-Carrier / Berger [`ModalNonlinearity::QuarticStretching`],
//! complete-square CSR [`ModalNonlinearity::FactoredAiryShell`],
//! Risse-Hélie-Bilbao (DAFx25) skew-symmetric drift regulation, and
//! Russo et al. (POMA 2025) passive Relaxation-SAV (r-SAV).

use crate::math::simd;
use crate::phs::modal_bank::ModalBank;

/// Energy-quadratised conservative self-nonlinearities attached to a [`ModalBank`].
#[derive(Clone, Debug)]
pub enum ModalNonlinearity {
    /// Kirchhoff-Carrier stiff string or Berger circular membrane quartic stretching:
    /// `V(x) = (alpha / 4) * (sum_k gamma_k * x_k^2)^2 >= 0` (`x_k = q_k / omega_k`), 1 SAV scalar.
    QuarticStretching {
        /// Nonlinear stretching stiffness coefficient `alpha >= 0`.
        alpha: f64,
        /// Strict positivity shift `C_0 > 0`.
        shift_c0: f64,
        /// Risse-Hélie-Bilbao (DAFx25) skew-symmetric drift-regulator gain `lambda >= 0`.
        drift_lambda: f64,
        /// Modal strain weights `gamma_k >= 0` (padded to `padded_len`).
        gamma: Box<[f64]>,
        /// Pre-allocated SAV gradient scratch buffer (padded to `padded_len`).
        g_scratch: Box<[f64]>,
        /// Scalar auxiliary variable `r = sqrt(2 * (V(x) + C_0))`.
        r_sav: f64,
    },
    /// Factored nonnegative complete-square Airy-stress shallow-shell FvK potential:
    /// `eta_p(x) = sum_{(j,k) in CSR(p)} Gamma_{p,jk} x_j x_k + sum_k kappa_{p,k} x_k`,
    /// `V_shell(x) = 0.25 * sum_p mu_p * eta_p(x)^2 >= 0`.
    FactoredAiryShell {
        /// Number of in-plane Airy stress modes `N_phi`.
        n_airy: usize,
        /// Strict positivity shift `C_0 > 0`.
        shift_c0: f64,
        /// Risse-Hélie-Bilbao (DAFx25) skew-symmetric drift-regulator gain `lambda >= 0`.
        drift_lambda: f64,
        /// Strictly positive Airy modal stiffness weights `mu_p > 0` (`[n_airy]`).
        mu_p: Box<[f64]>,
        /// CSR row pointers for quadratic coupling `[n_airy + 1]`.
        row_ptr: Box<[u32]>,
        /// CSR first flexural mode index `j` (`[nnz]`).
        col_j: Box<[u16]>,
        /// CSR second flexural mode index `k` (`[nnz]`).
        col_k: Box<[u16]>,
        /// CSR coupling coefficients `Gamma_{p,jk}` (`[nnz]`).
        gamma_val: Box<[f64]>,
        /// CSR row pointers for linear shallow-shell curvature `[n_airy + 1]`.
        curv_ptr: Box<[u32]>,
        /// CSR curvature mode indices `[nnz_curv]`.
        curv_mode: Box<[u16]>,
        /// CSR linear curvature coefficients `kappa_{p,k}` (`[nnz_curv]`).
        curv_val: Box<[f64]>,
        /// Pre-allocated Airy amplitude scratch `[n_airy]`.
        eta_scratch: Box<[f64]>,
        /// Pre-allocated SAV gradient scratch `[padded_len]`.
        g_scratch: Box<[f64]>,
        /// Scalar auxiliary variable `r = sqrt(2 * (V_shell(x) + C_0))`.
        r_sav: f64,
    },
}

impl ModalBank {
    /// Recomputes `r_sav = sqrt(2 * (V(x) + C_0))` from the current modal displacement `q`.
    pub fn sync_sav_from_state(&mut self) {
        if let Some(ref mut nl) = self.nonlinear {
            let v = eval_potential_only(nl, &self.q, &self.inv_omega_prewarped);
            match nl {
                ModalNonlinearity::QuarticStretching {
                    shift_c0, r_sav, ..
                }
                | ModalNonlinearity::FactoredAiryShell {
                    shift_c0, r_sav, ..
                } => {
                    *r_sav = (2.0 * (v + *shift_c0)).max(0.0).sqrt();
                }
            }
        }
    }

    /// Evaluates `(V, g_mod, r_sav)` at live state `(q, p)` with DAFx25 skew-symmetric drift regulation.
    pub fn eval_sav_gradient(&mut self) -> Option<(f64, &[f64], f64)> {
        self.eval_sav_gradient_on(false)
    }

    /// Evaluate the same linear midpoint predictor used by the autonomous SAV step.
    /// A coupled Schur solve calls this after prediction and before scattering any port forces.
    pub(crate) fn eval_sav_gradient_predicted(&mut self) -> Option<(f64, &[f64], f64)> {
        self.eval_sav_gradient_on(true)
    }

    /// Commit the coupled midpoint value without exposing the auxiliary coordinate to a recipe.
    pub(crate) fn commit_sav_midpoint(&mut self, midpoint: f64) {
        if let Some(nl) = self.nonlinear.as_mut() {
            let r = match nl {
                ModalNonlinearity::QuarticStretching { r_sav, .. }
                | ModalNonlinearity::FactoredAiryShell { r_sav, .. } => r_sav,
            };
            *r = 2.0 * midpoint - *r;
            self.sav_steps_executed += 1;
        }
    }

    fn eval_sav_gradient_on(&mut self, use_midpoint: bool) -> Option<(f64, &[f64], f64)> {
        let level = self.simd_level();
        let nl = self.nonlinear.as_mut()?;
        let (q_ref, p_ref) = if use_midpoint {
            (&self.q_mid[..], &self.p_mid[..])
        } else {
            (&self.q[..], &self.p[..])
        };
        let v_curr_opt = if use_midpoint {
            let need = match nl {
                ModalNonlinearity::QuarticStretching { drift_lambda, .. }
                | ModalNonlinearity::FactoredAiryShell { drift_lambda, .. } => *drift_lambda > 0.0,
            };
            need.then(|| eval_potential_only(nl, &self.q, &self.inv_omega_prewarped))
        } else {
            None
        };
        let (v_pot, shift_c0, drift_lambda, r_sav, g_scratch) =
            eval_grad_into_scratch(nl, q_ref, &self.inv_omega_prewarped);
        let denom_e = (2.0 * (v_pot + shift_c0)).max(1e-30).sqrt();
        let denom_curr = v_curr_opt
            .map(|vc| (2.0 * (vc + shift_c0)).max(1e-30).sqrt())
            .unwrap_or(denom_e);
        let eps_drift = r_sav - denom_curr;
        let v_norm2 = simd::dot_f64(level, p_ref, p_ref) + 1e-18;
        let reg_scale = -drift_lambda * eps_drift / v_norm2;
        for k in 0..self.padded_len {
            if self.omega_prewarped[k] > 0.0 {
                g_scratch[k] = g_scratch[k] / denom_e + reg_scale * p_ref[k];
            } else {
                g_scratch[k] = 0.0;
            }
        }
        Some((v_pot, g_scratch, r_sav))
    }

    /// Exports cancellation-free `f32` incremental Cayley tables `(dm1, sn)` for GPU / `f32` SIMD.
    ///
    /// Computes `delta_cos = -2*a^2/(1+a^2)`, `d_m1 = exp_m1(-sigma * dt)`,
    /// `dm1 = d_m1 + delta_cos + d_m1 * delta_cos`, and `sn = (1 + d_m1) * 2*a/(1+a^2)` in `f64`
    /// before rounding to `f32`, eliminating `1 - a^2` cancellation at low bass frequencies.
    pub fn export_cayley_incremental_f32(&self, dt: f64, dm1_out: &mut [f32], sn_out: &mut [f32]) {
        let n = self.padded_len.min(dm1_out.len()).min(sn_out.len());
        for k in 0..n {
            let w = self.omega_prewarped[k];
            if w <= 0.0 {
                dm1_out[k] = -1.0;
                sn_out[k] = 0.0;
                continue;
            }
            let a = 0.5 * w * dt;
            let inv = 1.0 / (1.0 + a * a);
            let delta_cos = -2.0 * a * a * inv;
            let sn0 = 2.0 * a * inv;
            let d_m1 = (-self.sigma_eff[k] * dt).exp_m1();
            dm1_out[k] = (d_m1 + delta_cos + d_m1 * delta_cos) as f32;
            sn_out[k] = ((1.0 + d_m1) * sn0) as f32;
        }
    }

    /// Advances one conservative midpoint SAV step for a bank carrying [`ModalNonlinearity`].
    ///
    /// Returns the exact physical modal dissipation (J, `>= 0`) over this step.
    pub fn step_nonlinear_sav_simd(&mut self, dt: f64) -> f64 {
        self.predict_midpoint_simd(dt);
        if self.nonlinear.is_none() {
            let diss = self.midpoint_dissipation_j(dt);
            self.reflect_state_simd();
            return diss;
        }
        let h = 0.5 * dt;
        // Evaluate SAV gradient at linear midpoint predictor (q_mid, p_mid) for exact O(dt^2) accuracy
        // while preserving exact Theorem 1 skew-symmetric discrete energy conservation.
        let r_old = match self.eval_sav_gradient_on(true) {
            Some((_, _, r)) => r,
            None => return 0.0,
        };
        let level = self.simd_level();
        let (s_unforced, m_gg) = match self.nonlinear.as_ref() {
            Some(ModalNonlinearity::QuarticStretching { g_scratch, .. })
            | Some(ModalNonlinearity::FactoredAiryShell { g_scratch, .. }) => {
                let s0 = simd::dot_f64(level, g_scratch, &self.p_mid);
                let m = simd::dot3_f64(level, g_scratch, g_scratch, &self.inv_mid_denom);
                (s0, m)
            }
            None => return 0.0,
        };
        let r_mid = (r_old + h * s_unforced) / (1.0 + h * h * m_gg);
        let r_new = 2.0 * r_mid - r_old;
        if let Some(ref mut nl) = self.nonlinear {
            let g_slice: &[f64] = match nl {
                ModalNonlinearity::QuarticStretching {
                    g_scratch, r_sav, ..
                }
                | ModalNonlinearity::FactoredAiryShell {
                    g_scratch, r_sav, ..
                } => {
                    *r_sav = r_new;
                    g_scratch
                }
            };
            simd::scatter_midpoint_f64(
                level,
                dt,
                -r_mid,
                &self.omega_prewarped,
                &self.inv_mid_denom,
                g_slice,
                &mut self.q_mid,
                &mut self.p_mid,
            );
        }
        let diss = self.midpoint_dissipation_j(dt);
        self.sav_steps_executed += 1;
        self.reflect_state_simd();
        diss
    }

    /// Applies Russo et al. (POMA 2025) closed-form passive Relaxation-SAV (r-SAV) snap.
    ///
    /// Strictly disabled in `lossless_audit` mode so `Delta H == 0` holds to machine precision.
    pub fn apply_rsav_relaxation(&mut self, dissipated_budget_j: f64) {
        if self.lossless_audit || dissipated_budget_j < 0.0 {
            return;
        }
        let Some(ref mut nl) = self.nonlinear else {
            return;
        };
        let v_now = eval_potential_only(nl, &self.q, &self.inv_omega_prewarped);
        let (shift_c0, r_sav) = match nl {
            ModalNonlinearity::QuarticStretching {
                shift_c0, r_sav, ..
            }
            | ModalNonlinearity::FactoredAiryShell {
                shift_c0, r_sav, ..
            } => (*shift_c0, r_sav),
        };
        let r_hat = (2.0 * (v_now + shift_c0)).max(0.0).sqrt();
        let r_cur = *r_sav;
        let max_sq = r_cur * r_cur + 2.0 * dissipated_budget_j;
        if r_hat * r_hat <= max_sq {
            *r_sav = r_hat;
        } else {
            let r_cap = max_sq.max(0.0).sqrt();
            *r_sav = r_hat.clamp(-r_cap, r_cap);
        }
    }

    /// Returns stored SAV nonlinear auxiliary energy `0.5 * r_sav^2` (or `0.0` if linear).
    #[inline]
    pub fn sav_energy_j(&self) -> f64 {
        match &self.nonlinear {
            Some(ModalNonlinearity::QuarticStretching { r_sav, .. })
            | Some(ModalNonlinearity::FactoredAiryShell { r_sav, .. }) => 0.5 * r_sav * r_sav,
            None => 0.0,
        }
    }
}

pub(crate) fn pad_nonlinearity(
    nl: ModalNonlinearity,
    padded_len: usize,
) -> Result<ModalNonlinearity, &'static str> {
    match nl {
        ModalNonlinearity::QuarticStretching {
            alpha,
            shift_c0,
            drift_lambda,
            gamma,
            ..
        } => {
            if alpha < 0.0 || shift_c0 <= 0.0 || drift_lambda < 0.0 {
                return Err(
                    "QuarticStretching requires alpha >= 0, shift_c0 > 0, drift_lambda >= 0",
                );
            }
            let mut g_pad = vec![0.0_f64; padded_len].into_boxed_slice();
            let n = gamma.len().min(padded_len);
            g_pad[..n].copy_from_slice(&gamma[..n]);
            Ok(ModalNonlinearity::QuarticStretching {
                alpha,
                shift_c0,
                drift_lambda,
                gamma: g_pad,
                g_scratch: vec![0.0_f64; padded_len].into_boxed_slice(),
                r_sav: (2.0 * shift_c0).sqrt(),
            })
        }
        ModalNonlinearity::FactoredAiryShell {
            n_airy,
            shift_c0,
            drift_lambda,
            mu_p,
            row_ptr,
            col_j,
            col_k,
            gamma_val,
            curv_ptr,
            curv_mode,
            curv_val,
            ..
        } => {
            if shift_c0 <= 0.0
                || drift_lambda < 0.0
                || mu_p.len() != n_airy
                || row_ptr.len() != n_airy + 1
                || curv_ptr.len() != n_airy + 1
                || mu_p.iter().any(|&v| v < 0.0 || !v.is_finite())
            {
                return Err("invalid FactoredAiryShell CSR dimensions or negative mu_p");
            }
            Ok(ModalNonlinearity::FactoredAiryShell {
                n_airy,
                shift_c0,
                drift_lambda,
                mu_p,
                row_ptr,
                col_j,
                col_k,
                gamma_val,
                curv_ptr,
                curv_mode,
                curv_val,
                eta_scratch: vec![0.0_f64; n_airy].into_boxed_slice(),
                g_scratch: vec![0.0_f64; padded_len].into_boxed_slice(),
                r_sav: (2.0 * shift_c0).sqrt(),
            })
        }
    }
}

fn eval_potential_only(nl: &mut ModalNonlinearity, q: &[f64], inv_omega: &[f64]) -> f64 {
    match nl {
        ModalNonlinearity::QuarticStretching { alpha, gamma, .. } => {
            let mut s = 0.0_f64;
            for k in 0..q.len() {
                let x = q[k] * inv_omega[k];
                s += gamma[k] * x * x;
            }
            0.25 * (*alpha) * s * s
        }
        ModalNonlinearity::FactoredAiryShell {
            n_airy,
            mu_p,
            row_ptr,
            col_j,
            col_k,
            gamma_val,
            curv_ptr,
            curv_mode,
            curv_val,
            eta_scratch,
            ..
        } => {
            let mut v = 0.0_f64;
            for p in 0..*n_airy {
                let mut eta = 0.0_f64;
                for e in row_ptr[p] as usize..row_ptr[p + 1] as usize {
                    let j = col_j[e] as usize;
                    let k = col_k[e] as usize;
                    eta += gamma_val[e] * (q[j] * inv_omega[j]) * (q[k] * inv_omega[k]);
                }
                for c in curv_ptr[p] as usize..curv_ptr[p + 1] as usize {
                    let m = curv_mode[c] as usize;
                    eta += curv_val[c] * (q[m] * inv_omega[m]);
                }
                eta_scratch[p] = eta;
                v += 0.25 * mu_p[p] * eta * eta;
            }
            v
        }
    }
}

fn eval_grad_into_scratch<'a>(
    nl: &'a mut ModalNonlinearity,
    q: &[f64],
    inv_omega: &[f64],
) -> (f64, f64, f64, f64, &'a mut [f64]) {
    match nl {
        ModalNonlinearity::QuarticStretching {
            alpha,
            shift_c0,
            drift_lambda,
            gamma,
            g_scratch,
            r_sav,
        } => {
            let v = eval_quartic_grad(*alpha, gamma, q, inv_omega, g_scratch);
            (v, *shift_c0, *drift_lambda, *r_sav, g_scratch)
        }
        ModalNonlinearity::FactoredAiryShell {
            n_airy,
            shift_c0,
            drift_lambda,
            mu_p,
            row_ptr,
            col_j,
            col_k,
            gamma_val,
            curv_ptr,
            curv_mode,
            curv_val,
            eta_scratch,
            g_scratch,
            r_sav,
        } => {
            let v = eval_airy_shell_grad(
                *n_airy,
                mu_p,
                row_ptr,
                col_j,
                col_k,
                gamma_val,
                curv_ptr,
                curv_mode,
                curv_val,
                q,
                inv_omega,
                eta_scratch,
                g_scratch,
            );
            (v, *shift_c0, *drift_lambda, *r_sav, g_scratch)
        }
    }
}

fn eval_quartic_grad(
    alpha: f64,
    gamma: &[f64],
    q: &[f64],
    inv_omega: &[f64],
    g_scratch: &mut [f64],
) -> f64 {
    let mut s = 0.0_f64;
    for k in 0..q.len() {
        let x = q[k] * inv_omega[k];
        s += gamma[k] * x * x;
    }
    let coeff = alpha * s;
    for k in 0..q.len() {
        g_scratch[k] = coeff * gamma[k] * (q[k] * inv_omega[k]);
    }
    0.25 * alpha * s * s
}

#[allow(clippy::too_many_arguments)]
fn eval_airy_shell_grad(
    n_airy: usize,
    mu_p: &[f64],
    row_ptr: &[u32],
    col_j: &[u16],
    col_k: &[u16],
    gamma_val: &[f64],
    curv_ptr: &[u32],
    curv_mode: &[u16],
    curv_val: &[f64],
    q: &[f64],
    inv_omega: &[f64],
    eta_scratch: &mut [f64],
    g_scratch: &mut [f64],
) -> f64 {
    g_scratch.fill(0.0);
    let mut v = 0.0_f64;
    for p in 0..n_airy {
        let mut eta = 0.0_f64;
        for e in row_ptr[p] as usize..row_ptr[p + 1] as usize {
            let (j, k) = (col_j[e] as usize, col_k[e] as usize);
            eta += gamma_val[e] * (q[j] * inv_omega[j]) * (q[k] * inv_omega[k]);
        }
        for c in curv_ptr[p] as usize..curv_ptr[p + 1] as usize {
            let m = curv_mode[c] as usize;
            eta += curv_val[c] * (q[m] * inv_omega[m]);
        }
        eta_scratch[p] = eta;
        v += 0.25 * mu_p[p] * eta * eta;
        let wp = 0.5 * mu_p[p] * eta;
        for e in row_ptr[p] as usize..row_ptr[p + 1] as usize {
            let (j, k) = (col_j[e] as usize, col_k[e] as usize);
            let g = gamma_val[e];
            let iw_j = inv_omega[j];
            let iw_k = inv_omega[k];
            if iw_j > 0.0 && iw_k > 0.0 {
                g_scratch[j] += wp * g * (q[k] * iw_k);
                g_scratch[k] += wp * g * (q[j] * iw_j);
            }
        }
        for c in curv_ptr[p] as usize..curv_ptr[p + 1] as usize {
            let m = curv_mode[c] as usize;
            if inv_omega[m] > 0.0 {
                g_scratch[m] += wp * curv_val[c];
            }
        }
    }
    v
}
