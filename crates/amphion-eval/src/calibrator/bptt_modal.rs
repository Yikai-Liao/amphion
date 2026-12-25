//! Reusable Stage-2 reverse-mode BPTT adjoint helper for coupled [`ModalBank`] +
//! [`UnitaryFdnBank`] radiating bodies, plus central-FD gradient verification and Adam.
//!
//! # Information Hiding & Zero-Duplication Contract
//! - **Reuses** [`ModalBank::step_exact_simd`], [`UnitaryFdnBank::step_coupled_modal`],
//!   and [`amphion_core::phs::cavity_fdn::apply_unitary_mixer`] directly — zero duplicated
//!   FWHT, Givens-Householder, or Cayley rotation loops!
//! - **Contract**: Computes exact reverse-mode analytical gradients w.r.t. modal decay rates
//!   `sigma_s_inv`, vertical/horizontal bridge input admittances `(bw_v, bw_h)`, modal
//!   radiation weights `modal_rad`, FDN Givens wave-port angles `phi`, FDN passive feedback
//!   gains `gain`, and FDN mono radiation weights `fdn_rad`.

use amphion_core::phs::cavity_fdn::{MAX_FDN_CHANNELS, apply_unitary_mixer};
use amphion_core::phs::{ModalBank, ModalDiscretization, PassiveSubsystem, UnitaryFdnBank};
use serde::{Deserialize, Serialize};

pub use super::cma_es::AdamOptimizer;

/// Analytical gradients computed by [`ModalFdnBpttModel::forward_and_backward`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BpttGradients {
    /// `dL / d(sigma_s_inv[m])` for each active modal slot `m in 0..n_modes`.
    pub d_sigma: Vec<f64>,
    /// `dL / d(bw_v[m])` vertical drive admittance gradients.
    pub d_bw_v: Vec<f64>,
    /// `dL / d(bw_h[m])` horizontal drive admittance gradients.
    pub d_bw_h: Vec<f64>,
    /// `dL / d(modal_rad[m])` modal mono radiation gradients.
    pub d_modal_rad: Vec<f64>,
    /// `dL / d(fdn_phi[ch])` Givens wave-port coupling angle gradients (empty if no FDN).
    pub d_fdn_phi: Vec<f64>,
    /// `dL / d(fdn_gain[ch])` FDN passive feedback gain gradients (empty if no FDN).
    pub d_fdn_gain: Vec<f64>,
    /// `dL / d(fdn_rad[ch])` FDN mono radiation gradients (empty if no FDN).
    pub d_fdn_rad: Vec<f64>,
}

/// Single-parameter central finite-difference gradient check record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BpttFdCheck {
    /// Parameter group name (`"sigma"`, `"bw_v"`, `"bw_h"`, `"modal_rad"`, `"fdn_phi"`, `"fdn_gain"`, `"fdn_rad"`).
    pub group: String,
    /// Element index inside the group.
    pub index: usize,
    /// Analytical reverse-mode BPTT gradient.
    pub analytical: f64,
    /// Central finite-difference estimate `(L(+eps) - L(-eps)) / (2 * eps)`.
    pub central_fd: f64,
    /// Relative error `|an - fd| / max(|an|, |fd|, 1e-8)`.
    pub rel_err: f64,
}

/// Summary report emitted by [`ModalFdnBpttModel::verify_central_fd`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BpttFdReport {
    /// Worst relative error across all checked parameter groups.
    pub max_rel_err: f64,
    /// True iff `max_rel_err < tol`.
    pub passed: bool,
    /// Individual coordinate checks.
    pub checks: Vec<BpttFdCheck>,
}

/// Differentiable radiating body wrapper directly over [`ModalBank`] + optional [`UnitaryFdnBank`].
#[derive(Clone, Debug)]
pub struct ModalFdnBpttModel {
    /// Passive Cayley [`ModalBank`] (`PrewarpedCayley` or `RationalCayley`).
    pub bank: ModalBank,
    /// Number of logical modes differentiated (`<= bank.padded_len`).
    pub n_modes: usize,
    /// Sample rate in hertz matching `bank.prepare(sr)`.
    pub sample_rate_hz: f64,
    /// Vertical input drive coupling weights `[n_modes]`.
    pub bw_v: Vec<f64>,
    /// Horizontal input drive coupling weights `[n_modes]`.
    pub bw_h: Vec<f64>,
    /// Mono modal radiation tap weights `[n_modes]`.
    pub modal_rad: Vec<f64>,
    /// Optional coupled [`UnitaryFdnBank`] (`lp_alpha == 1.0` for exact linear adjoint).
    pub fdn: Option<UnitaryFdnBank>,
    /// Modal indices coupled to each FDN channel (`len <= fdn.channels`).
    pub coupled_modes: Vec<usize>,
}

impl ModalFdnBpttModel {
    /// Validates discretization compatibility and constructs a differentiable modal/FDN model.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mut bank: ModalBank,
        n_modes: usize,
        sample_rate_hz: f64,
        bw_v: Vec<f64>,
        bw_h: Vec<f64>,
        modal_rad: Vec<f64>,
        mut fdn: Option<UnitaryFdnBank>,
        coupled_modes: Vec<usize>,
    ) -> Result<Self, &'static str> {
        if bank.discretization == ModalDiscretization::ExactZoh {
            return Err("ModalFdnBpttModel requires PrewarpedCayley or RationalCayley ModalBank");
        }
        if n_modes == 0 || n_modes > bank.padded_len {
            return Err("n_modes must be in 1..=bank.padded_len");
        }
        if bw_v.len() != n_modes || bw_h.len() != n_modes || modal_rad.len() != n_modes {
            return Err("bw_v, bw_h, and modal_rad must have length n_modes");
        }
        bank.prepare(sample_rate_hz)?;
        if let Some(ref mut f) = fdn {
            f.prepare(sample_rate_hz)?;
            f.lp_alpha = 1.0;
        }
        Ok(Self {
            bank,
            n_modes,
            sample_rate_hz,
            bw_v,
            bw_h,
            modal_rad,
            fdn,
            coupled_modes,
        })
    }

    /// Runs the forward trajectory strictly through `ModalBank::step_exact_simd` and
    /// `UnitaryFdnBank::step_coupled_modal`.
    pub fn forward(&mut self, drive_v: &[f64], drive_h: &[f64]) -> Vec<f64> {
        let frames = drive_v.len().min(drive_h.len());
        self.bank.reset();
        if let Some(ref mut f) = self.fdn {
            f.reset();
        }
        let mut out = vec![0.0_f64; frames];
        for t in 0..frames {
            self.bank.step_exact_simd(None);
            let (fv, fh) = (drive_v[t], drive_h[t]);
            for m in 0..self.n_modes {
                self.bank.p[m] += fv * self.bw_v[m] + fh * self.bw_h[m];
            }
            let mut y = 0.0_f64;
            if let Some(ref mut f) = self.fdn {
                let (fl, fr) = f.step_coupled_modal(&mut self.bank.p, &self.coupled_modes);
                y += 0.5 * (fl + fr);
            }
            for m in 0..self.n_modes {
                y += self.bank.p[m] * self.modal_rad[m];
            }
            out[t] = y;
        }
        out
    }

    /// Runs forward synthesis and exact reverse-mode BPTT given `loss_and_dy(y) -> (loss, dL/dy)`.
    pub fn forward_and_backward<L>(
        &mut self,
        drive_v: &[f64],
        drive_h: &[f64],
        loss_and_dy: L,
    ) -> (f64, BpttGradients)
    where
        L: FnOnce(&[f64]) -> (f64, Vec<f64>),
    {
        let frames = drive_v.len().min(drive_h.len());
        let nm = self.n_modes;
        let fc = self.fdn.as_ref().map_or(0, |f| f.channels);

        self.bank.reset();
        if let Some(ref mut f) = self.fdn {
            f.reset();
        }

        let mut q_pre = vec![0.0_f64; frames * nm];
        let mut p_pre = vec![0.0_f64; frames * nm];
        let mut p_post = vec![0.0_f64; frames * nm];
        let mut vb_pre = vec![0.0_f64; frames * fc];
        let mut y_raw_hist = vec![0.0_f64; frames * fc];
        let mut wm_hist = vec![0.0_f64; frames * fc];
        let mut out = vec![0.0_f64; frames];

        for t in 0..frames {
            let mb = t * nm;
            q_pre[mb..mb + nm].copy_from_slice(&self.bank.q[..nm]);
            p_pre[mb..mb + nm].copy_from_slice(&self.bank.p[..nm]);

            self.bank.step_exact_simd(None);
            let (fv, fh) = (drive_v[t], drive_h[t]);
            for m in 0..nm {
                self.bank.p[m] += fv * self.bw_v[m] + fh * self.bw_h[m];
            }

            let mut y = 0.0_f64;
            if let Some(ref mut f) = self.fdn {
                let fb = t * fc;
                let mut mix_tmp = [0.0_f64; MAX_FDN_CHANNELS];
                for ch in 0..fc {
                    let raw = f.buf[f.offsets[ch] + f.ptrs[ch]];
                    y_raw_hist[fb + ch] = raw;
                    mix_tmp[ch] = raw;
                    if let Some(&m_idx) = self.coupled_modes.get(ch)
                        && m_idx < nm
                    {
                        vb_pre[fb + ch] = self.bank.p[m_idx];
                    }
                }
                apply_unitary_mixer(f.mixer, &mut mix_tmp[..fc]);
                wm_hist[fb..fb + fc].copy_from_slice(&mix_tmp[..fc]);
                let (fl, fr) = f.step_coupled_modal(&mut self.bank.p, &self.coupled_modes);
                y += 0.5 * (fl + fr);
            }
            p_post[mb..mb + nm].copy_from_slice(&self.bank.p[..nm]);
            for m in 0..nm {
                y += self.bank.p[m] * self.modal_rad[m];
            }
            out[t] = y;
        }

        let (loss, dl_dy) = loss_and_dy(&out);
        let grads = self.reverse_pass(
            frames,
            drive_v,
            drive_h,
            &dl_dy,
            &q_pre,
            &p_pre,
            &p_post,
            &vb_pre,
            &y_raw_hist,
            &wm_hist,
        );
        (loss, grads)
    }

    #[allow(clippy::too_many_arguments)]
    fn reverse_pass(
        &self,
        frames: usize,
        drive_v: &[f64],
        drive_h: &[f64],
        dl_dy: &[f64],
        q_pre: &[f64],
        p_pre: &[f64],
        p_post: &[f64],
        vb_pre: &[f64],
        y_raw_hist: &[f64],
        wm_hist: &[f64],
    ) -> BpttGradients {
        let nm = self.n_modes;
        let fc = self.fdn.as_ref().map_or(0, |f| f.channels);
        let dt = 1.0 / self.sample_rate_hz;

        let mut adj_q = vec![0.0_f64; nm];
        let mut adj_p = vec![0.0_f64; nm];
        let mut adj_fdn = vec![0.0_f64; self.fdn.as_ref().map_or(0, |f| f.buf.len())];
        let mut g = BpttGradients {
            d_sigma: vec![0.0; nm],
            d_bw_v: vec![0.0; nm],
            d_bw_h: vec![0.0; nm],
            d_modal_rad: vec![0.0; nm],
            d_fdn_phi: vec![0.0; fc],
            d_fdn_gain: vec![0.0; fc],
            d_fdn_rad: vec![0.0; fc],
        };

        for t in (0..frames).rev() {
            let gp = dl_dy.get(t).copied().unwrap_or(0.0);
            let mb = t * nm;
            for m in 0..nm {
                g.d_modal_rad[m] += gp * p_post[mb + m];
                adj_p[m] += gp * self.modal_rad[m];
            }
            if let Some(ref f) = self.fdn {
                self.reverse_fdn_step(
                    f,
                    t,
                    gp,
                    vb_pre,
                    y_raw_hist,
                    wm_hist,
                    &mut adj_p,
                    &mut adj_fdn,
                    &mut g,
                );
            }
            let (fv, fh) = (drive_v[t], drive_h[t]);
            for m in 0..nm {
                let (ap, aq) = (adj_p[m], adj_q[m]);
                g.d_bw_v[m] += ap * fv;
                g.d_bw_h[m] += ap * fh;
                let (q0, p0) = (q_pre[mb + m], p_pre[mb + m]);
                let (aqq, aqp, apq, app) = (
                    self.bank.a_qq[m],
                    self.bank.a_qp[m],
                    self.bank.a_pq[m],
                    self.bank.a_pp[m],
                );
                g.d_sigma[m] += -dt * (aq * (aqq * q0 + aqp * p0) + ap * (apq * q0 + app * p0));
                adj_q[m] = aqq * aq + apq * ap;
                adj_p[m] = aqp * aq + app * ap;
            }
        }
        g
    }

    #[allow(clippy::too_many_arguments)]
    fn reverse_fdn_step(
        &self,
        f: &UnitaryFdnBank,
        t: usize,
        gp: f64,
        vb_pre: &[f64],
        y_raw_hist: &[f64],
        wm_hist: &[f64],
        adj_p: &mut [f64],
        adj_fdn: &mut [f64],
        g: &mut BpttGradients,
    ) {
        let fc = f.channels;
        let fb = t * fc;
        let mut adj_y_raw = [0.0_f64; MAX_FDN_CHANNELS];
        let mut adj_wm = [0.0_f64; MAX_FDN_CHANNELS];
        for ch in 0..fc {
            let fdn_rad_m = 0.5 * (f.rad_l[ch] + f.rad_r[ch]);
            g.d_fdn_rad[ch] += gp * y_raw_hist[fb + ch];
            adj_y_raw[ch] = gp * fdn_rad_m;

            let ptr = t % f.lens[ch];
            let awin = adj_fdn[f.offsets[ch] + ptr];
            let gain = if f.lossless_audit { 1.0 } else { f.gain[ch] };
            let wm = wm_hist[fb + ch];

            if let Some(&m_idx) = self.coupled_modes.get(ch)
                && m_idx < self.n_modes
            {
                let vb = vb_pre[fb + ch];
                let (cs, sn) = (f.cos_port[ch], f.sin_port[ch]);
                let p_next = cs * vb + sn * wm;
                let w_pre = cs * wm - sn * vb;
                g.d_fdn_gain[ch] += awin * w_pre;
                let awpre = awin * gain;
                let ap = adj_p[m_idx];
                g.d_fdn_phi[ch] += ap * w_pre - awpre * p_next;
                adj_p[m_idx] = ap * cs - awpre * sn;
                adj_wm[ch] = ap * sn + awpre * cs;
            } else {
                g.d_fdn_gain[ch] += awin * wm;
                adj_wm[ch] = awin * gain;
            }
        }
        apply_unitary_mixer(f.mixer, &mut adj_wm[..fc]);
        for ch in 0..fc {
            let ptr = t % f.lens[ch];
            adj_fdn[f.offsets[ch] + ptr] = adj_y_raw[ch] + adj_wm[ch];
        }
    }

    /// Verifies analytical reverse-mode BPTT gradients against central finite differences.
    pub fn verify_central_fd<L>(
        &self,
        drive_v: &[f64],
        drive_h: &[f64],
        eps: f64,
        tol: f64,
        loss_and_dy: L,
    ) -> BpttFdReport
    where
        L: Fn(&[f64]) -> (f64, Vec<f64>),
    {
        let mut base = self.clone();
        let (_, grads) = base.forward_and_backward(drive_v, drive_h, |y| loss_and_dy(y));
        let mut chk = FdChecker::new(self, drive_v, drive_h, eps, &loss_and_dy);
        let m = 0_usize;

        chk.run("sigma", m, grads.d_sigma[m], |mdl, s| {
            mdl.bank.sigma_s_inv[m] += s * eps;
            let _ = mdl.bank.prepare(mdl.sample_rate_hz);
        });
        chk.run("bw_v", m, grads.d_bw_v[m], |mdl, s| mdl.bw_v[m] += s * eps);
        chk.run("bw_h", m, grads.d_bw_h[m], |mdl, s| mdl.bw_h[m] += s * eps);
        chk.run("modal_rad", m, grads.d_modal_rad[m], |mdl, s| {
            mdl.modal_rad[m] += s * eps;
        });
        if self.fdn.is_some() {
            verify_fdn_fd(&mut chk, &grads, eps);
        }
        BpttFdReport {
            max_rel_err: chk.max_rel_err,
            passed: chk.max_rel_err.is_finite() && chk.max_rel_err < tol,
            checks: chk.checks,
        }
    }
}

fn verify_fdn_fd<L: Fn(&[f64]) -> (f64, Vec<f64>)>(
    chk: &mut FdChecker<'_, L>,
    grads: &BpttGradients,
    eps: f64,
) {
    let ch = 0_usize;
    chk.run("fdn_phi", ch, grads.d_fdn_phi[ch], |mdl, s| {
        if let Some(ref mut f) = mdl.fdn {
            let phi = f.sin_port[ch].atan2(f.cos_port[ch]) + s * eps;
            f.set_port_angle(ch, phi);
        }
    });
    chk.run("fdn_gain", ch, grads.d_fdn_gain[ch], |mdl, s| {
        if let Some(ref mut f) = mdl.fdn {
            f.gain[ch] += s * eps;
        }
    });
    chk.run("fdn_rad", ch, grads.d_fdn_rad[ch], |mdl, s| {
        if let Some(ref mut f) = mdl.fdn {
            f.rad_l[ch] += s * eps;
            f.rad_r[ch] += s * eps;
        }
    });
}

struct FdChecker<'a, L> {
    model: &'a ModalFdnBpttModel,
    drive_v: &'a [f64],
    drive_h: &'a [f64],
    eps: f64,
    loss_and_dy: &'a L,
    checks: Vec<BpttFdCheck>,
    max_rel_err: f64,
}

impl<'a, L: Fn(&[f64]) -> (f64, Vec<f64>)> FdChecker<'a, L> {
    fn new(
        model: &'a ModalFdnBpttModel,
        drive_v: &'a [f64],
        drive_h: &'a [f64],
        eps: f64,
        loss_and_dy: &'a L,
    ) -> Self {
        Self {
            model,
            drive_v,
            drive_h,
            eps,
            loss_and_dy,
            checks: Vec::new(),
            max_rel_err: 0.0,
        }
    }

    fn run<P: Fn(&mut ModalFdnBpttModel, f64)>(
        &mut self,
        group: &str,
        index: usize,
        analytical: f64,
        perturb: P,
    ) {
        let mut mp = self.model.clone();
        perturb(&mut mp, 1.0);
        let (lp, _) = (self.loss_and_dy)(&mp.forward(self.drive_v, self.drive_h));
        let mut mm = self.model.clone();
        perturb(&mut mm, -1.0);
        let (lm, _) = (self.loss_and_dy)(&mm.forward(self.drive_v, self.drive_h));
        let central_fd = (lp - lm) / (2.0 * self.eps);
        let rel_err =
            (analytical - central_fd).abs() / analytical.abs().max(central_fd.abs()).max(1e-8);
        self.max_rel_err = self.max_rel_err.max(rel_err);
        self.checks.push(BpttFdCheck {
            group: group.into(),
            index,
            analytical,
            central_fd,
            rel_err,
        });
    }
}
