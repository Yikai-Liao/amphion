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

use crate::metrics::fft::{Radix2Fft, periodic_hann};
use amphion_core::instruments::chordophones::ChordophoneGpuBodyTables;
use amphion_core::instruments::membranophones::MembranophoneBpttBundle;
use amphion_core::instruments::{PassiveBodyBaseline, PassiveBodyBpttPreset};
use amphion_core::phs::cavity_fdn::{MAX_FDN_CHANNELS, apply_unitary_mixer};
use amphion_core::phs::{
    FdnMixerKind, ModalBank, ModalBankSpec, ModalDiscretization, PassiveSubsystem, UnitaryFdnBank,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use std::time::Instant;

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
    /// `dL / d(bw_l[m])` longitudinal rosin-friction drive admittance gradients.
    pub d_bw_l: Vec<f64>,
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
    /// Longitudinal rosin-friction input drive coupling weights `[n_modes]`.
    pub bw_l: Vec<f64>,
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
            bw_l: vec![0.0; n_modes],
            modal_rad,
            fdn,
            coupled_modes,
        })
    }

    /// Attaches a 3rd passive longitudinal bridge drive admittance vector `bw_l` (`len == n_modes`).
    pub fn with_longitudinal_admittance(mut self, bw_l: Vec<f64>) -> Result<Self, &'static str> {
        if bw_l.len() != self.n_modes {
            return Err("bw_l must have length n_modes");
        }
        self.bw_l = bw_l;
        Ok(self)
    }

    /// Reconstructs a differentiable [`ModalFdnBpttModel`] and its [`PassiveBodyBaseline`]
    /// directly from a chordophone's [`ChordophoneGpuBodyTables`] at `sample_rate_hz`.
    ///
    /// Keeps all `fdn_channels` slots (`0..fdn_channels`) intact; when `0 < max_modes < tbl.upper_modes`,
    /// partitions the remaining `fdn_channels..tbl.upper_modes` table into contiguous full-spectrum
    /// buckets and preserves drive/radiation energy isometrically (`sqrt(bucket_active_count)`),
    /// rather than truncating high-frequency body modes.
    pub fn from_chordophone_gpu_tables(
        tbl: &ChordophoneGpuBodyTables,
        sample_rate_hz: f64,
        max_modes: usize,
    ) -> Result<(Self, PassiveBodyBaseline), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample_rate_hz must be finite and positive");
        }
        let dt = 1.0 / sample_rate_hz;
        let fc = tbl.fdn_channels.min(tbl.upper_modes);
        let limit = if max_modes == 0 {
            tbl.upper_modes
        } else {
            max_modes.max(fc).min(tbl.upper_modes)
        };
        let mut freq_hz = Vec::with_capacity(limit);
        let mut sigma_s_inv = Vec::with_capacity(limit);
        let mut bw_v = Vec::with_capacity(limit);
        let mut bw_h = Vec::with_capacity(limit);
        let mut rad_l = Vec::with_capacity(limit);
        let mut rad_r = Vec::with_capacity(limit);
        let mut modal_rad = Vec::with_capacity(limit);

        let is_slot_nonzero = |m: usize| -> bool {
            let base = m * 7;
            let bv = tbl.upper_params_f32[base + 3];
            let bh = tbl.upper_params_f32[base + 4];
            let rl = tbl.upper_params_f32[base + 5];
            let rr = tbl.upper_params_f32[base + 6];
            bv != 0.0 || bh != 0.0 || rl != 0.0 || rr != 0.0
        };
        let mut push_slot = |m: usize, weight_scale: f64| {
            let base = m * 7;
            let cs = f64::from(tbl.upper_params_f32[base]);
            let sn = f64::from(tbl.upper_params_f32[base + 1]);
            let dc = f64::from(tbl.upper_params_f32[base + 2]).clamp(1e-6, 0.999_999);
            let bv = f64::from(tbl.upper_params_f32[base + 3]) * weight_scale;
            let bh = f64::from(tbl.upper_params_f32[base + 4]) * weight_scale;
            let rl = f64::from(tbl.upper_params_f32[base + 5]) * weight_scale;
            let rr = f64::from(tbl.upper_params_f32[base + 6]) * weight_scale;
            let theta = sn.atan2(cs).abs().clamp(1e-5, std::f64::consts::PI - 1e-4);
            let f = (theta / (TAU * dt)).clamp(20.0, 0.43 * sample_rate_hz);
            let sig = (-dc.ln() / dt).clamp(0.5, 16_000.0);
            freq_hz.push(f);
            sigma_s_inv.push(sig);
            bw_v.push(bv);
            bw_h.push(bh);
            rad_l.push(rl);
            rad_r.push(rr);
            modal_rad.push(0.5 * (rl + rr));
        };

        // Preserve all FDN-coupled slots 0..fc verbatim.
        for m in 0..fc {
            push_slot(m, 1.0);
        }
        // Preserve full spectrum across fc..tbl.upper_modes via energy-isometric bucketing.
        let rem_keep = limit - fc;
        let src_rem = tbl.upper_modes - fc;
        if rem_keep == src_rem {
            for m in fc..tbl.upper_modes {
                push_slot(m, 1.0);
            }
        } else if rem_keep > 0 && src_rem > 0 {
            for j in 0..rem_keep {
                let b0 = fc + (j * src_rem) / rem_keep;
                let b1 = fc + ((j + 1) * src_rem) / rem_keep;
                let mut active_cnt = 0_usize;
                let mut rep = (b0 + b1) / 2;
                let mut found_mid = false;
                let mid = (b0 + b1) / 2;
                let mut best_dist = usize::MAX;
                for m in b0..b1 {
                    if is_slot_nonzero(m) {
                        active_cnt += 1;
                        let dist = m.abs_diff(mid);
                        if !found_mid || dist < best_dist {
                            rep = m;
                            best_dist = dist;
                            found_mid = true;
                        }
                    }
                }
                let scale = if active_cnt > 0 {
                    (active_cnt as f64).sqrt()
                } else {
                    1.0
                };
                push_slot(rep, scale);
            }
        }

        let bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz,
                sigma_s_inv,
                inv_mass: vec![1.0; limit],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sample_rate_hz,
        )?;

        let (fdn, coupled_modes) = if tbl.fdn_channels > 0 {
            let fc = tbl.fdn_channels;
            let mut delays = Vec::with_capacity(fc);
            let mut rt60s = Vec::with_capacity(fc);
            for ch in 0..fc {
                let d_s = (tbl.fdn_lens[ch].max(2) as f64) * dt;
                let g = f64::from(tbl.fdn_params_f32[ch * 5 + 2]).clamp(1e-4, 0.999_95);
                let rt60 = (-6.907_755_278_982_137 * d_s / g.ln()).clamp(0.02, 20.0);
                delays.push(d_s);
                rt60s.push(rt60);
            }
            let mixer = match tbl.mixer_kind {
                FdnMixerKind::Fwht64 | FdnMixerKind::Fwht16 | FdnMixerKind::GivensDiffGfdn8 { .. } => {
                    tbl.mixer_kind
                }
            };
            let mut fdn =
                UnitaryFdnBank::new(mixer, &delays, &rt60s, 0.0, sample_rate_hz, sample_rate_hz.max(96_000.0))?;
            for ch in 0..fc {
                let base = ch * 5;
                let fcos = f64::from(tbl.fdn_params_f32[base]);
                let fsin = f64::from(tbl.fdn_params_f32[base + 1]);
                let fgain = f64::from(tbl.fdn_params_f32[base + 2]).clamp(1e-4, 0.999_95);
                fdn.set_port_angle(ch, fsin.atan2(fcos).abs());
                fdn.gain[ch] = fgain;
                fdn.rad_l[ch] = f64::from(tbl.fdn_params_f32[base + 3]);
                fdn.rad_r[ch] = f64::from(tbl.fdn_params_f32[base + 4]);
            }
            (Some(fdn), (0..fc).collect())
        } else {
            (None, Vec::new())
        };

        let baseline = PassiveBodyBaseline::from_modal_and_fdn(
            &bank,
            limit,
            &bw_v,
            &bw_h,
            &rad_l,
            &rad_r,
            fdn.as_ref(),
        )?;
        let model = Self::new(
            bank,
            limit,
            sample_rate_hz,
            bw_v,
            bw_h,
            modal_rad,
            fdn,
            coupled_modes,
        )?;
        Ok((model, baseline))
    }

    /// Reconstructs a differentiable [`ModalFdnBpttModel`] and its [`PassiveBodyBaseline`]
    /// directly from a membranophone's genuine physical [`MembranophoneBpttBundle`].
    pub fn from_membranophone_bptt_bundle(
        bundle: &MembranophoneBpttBundle,
        sample_rate_hz: f64,
    ) -> Result<(Self, PassiveBodyBaseline), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample_rate_hz must be finite and positive");
        }
        let nm = bundle.freq_hz.len();
        if nm == 0
            || bundle.sigma_s_inv.len() != nm
            || bundle.bw_v.len() != nm
            || bundle.bw_h.len() != nm
            || bundle.rad_l.len() != nm
            || bundle.rad_r.len() != nm
        {
            return Err("MembranophoneBpttBundle modal arrays must be non-empty and equal length");
        }
        let bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: bundle.freq_hz.clone(),
                sigma_s_inv: bundle.sigma_s_inv.clone(),
                inv_mass: vec![1.0; nm],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sample_rate_hz,
        )?;
        let (fdn, coupled_modes) = if !bundle.fdn_delays_s.is_empty() {
            let fc = bundle.fdn_delays_s.len();
            if fc != bundle.mixer_kind.channels()
                || bundle.fdn_phi_rad.len() != fc
                || bundle.fdn_gain.len() != fc
                || bundle.fdn_rad_l.len() != fc
                || bundle.fdn_rad_r.len() != fc
            {
                return Err("MembranophoneBpttBundle FDN arrays must match mixer channels");
            }
            let mut rt60s = Vec::with_capacity(fc);
            for ch in 0..fc {
                let d_s = bundle.fdn_delays_s[ch].max(1e-4);
                let g = bundle.fdn_gain[ch].clamp(1e-4, 0.999_95);
                rt60s.push((-6.907_755_278_982_137 * d_s / g.ln()).clamp(0.02, 20.0));
            }
            let mut fdn = UnitaryFdnBank::new(
                bundle.mixer_kind,
                &bundle.fdn_delays_s,
                &rt60s,
                0.0,
                sample_rate_hz,
                sample_rate_hz.max(96_000.0),
            )?;
            for ch in 0..fc {
                fdn.set_port_angle(ch, bundle.fdn_phi_rad[ch]);
                fdn.gain[ch] = bundle.fdn_gain[ch].clamp(1e-4, 0.999_95);
                fdn.rad_l[ch] = bundle.fdn_rad_l[ch];
                fdn.rad_r[ch] = bundle.fdn_rad_r[ch];
            }
            let coupled = if bundle.fdn_coupled_modes.len() == fc {
                bundle.fdn_coupled_modes.clone()
            } else {
                (0..fc).map(|c| (c * nm) / fc).collect()
            };
            (Some(fdn), coupled)
        } else {
            (None, Vec::new())
        };
        let baseline = PassiveBodyBaseline::from_modal_and_fdn(
            &bank,
            nm,
            &bundle.bw_v,
            &bundle.bw_h,
            &bundle.rad_l,
            &bundle.rad_r,
            fdn.as_ref(),
        )?;
        let modal_rad = baseline.modal_rad_mono();
        let model = Self::new(
            bank,
            nm,
            sample_rate_hz,
            bundle.bw_v.clone(),
            bundle.bw_h.clone(),
            modal_rad,
            fdn,
            coupled_modes,
        )?;
        Ok((model, baseline))
    }

    /// Applies projected [`PassiveBodyBpttPreset`] operators into this differentiable model in place.
    pub fn apply_bptt_preset(
        &mut self,
        preset: &PassiveBodyBpttPreset,
        baseline: &PassiveBodyBaseline,
    ) -> Result<(), &'static str> {
        self.apply_bptt_preset_with_long(preset, baseline, None)
    }

    /// Applies projected [`PassiveBodyBpttPreset`] operators including optional longitudinal
    /// baseline admittance `base_bw_l` scaled identically by the passive admittance operator.
    pub fn apply_bptt_preset_with_long(
        &mut self,
        preset: &PassiveBodyBpttPreset,
        baseline: &PassiveBodyBaseline,
        base_bw_l: Option<&[f64]>,
    ) -> Result<(), &'static str> {
        preset.validate()?;
        let ops = preset.project(baseline);
        let nm = self.n_modes.min(ops.sigma_s_inv.len());
        self.bank.sigma_s_inv[..nm].copy_from_slice(&ops.sigma_s_inv[..nm]);
        self.bank.prepare(self.sample_rate_hz)?;
        self.bw_v[..nm].copy_from_slice(&ops.bw_v[..nm]);
        self.bw_h[..nm].copy_from_slice(&ops.bw_h[..nm]);
        if let Some(bl) = base_bw_l {
            let nl = nm.min(bl.len());
            for m in 0..nl {
                let adm_scale = if baseline.bw_v[m].abs() > 1e-12 {
                    ops.bw_v[m] / baseline.bw_v[m]
                } else if baseline.bw_h[m].abs() > 1e-12 {
                    ops.bw_h[m] / baseline.bw_h[m]
                } else {
                    1.0
                };
                self.bw_l[m] = bl[m] * adm_scale;
            }
        }
        self.modal_rad[..nm].copy_from_slice(&ops.modal_rad_mono[..nm]);
        if let Some(ref mut f) = self.fdn {
            let fc = f.channels.min(ops.fdn_gain.len());
            for ch in 0..fc {
                f.set_port_angle(ch, ops.fdn_phi[ch]);
                f.gain[ch] = ops.fdn_gain[ch];
                f.rad_l[ch] = ops.fdn_rad_l[ch];
                f.rad_r[ch] = ops.fdn_rad_r[ch];
            }
            f.lp_alpha = 1.0;
        }
        Ok(())
    }

    /// Runs the 2-channel forward trajectory strictly through `ModalBank::step_exact_simd` and
    /// culled-mode-safe `UnitaryFdnBank::step_coupled_modal_bank`.
    pub fn forward(&mut self, drive_v: &[f64], drive_h: &[f64]) -> Vec<f64> {
        self.forward_3ch(drive_v, drive_h, &[])
    }

    /// Runs the 3-channel `(drive_v, drive_h, drive_l)` forward trajectory including longitudinal
    /// rosin-friction bridge excitation.
    pub fn forward_3ch(&mut self, drive_v: &[f64], drive_h: &[f64], drive_l: &[f64]) -> Vec<f64> {
        self.forward_3ch_with_aux(drive_v, drive_h, drive_l, &[])
    }

    /// Runs the 3-channel `(drive_v, drive_h, drive_l)` forward trajectory plus an optional fixed
    /// additive auxiliary radiation channel `aux_rad` (e.g. Helmholtz `A_0` monopole radiation).
    pub fn forward_3ch_with_aux(
        &mut self,
        drive_v: &[f64],
        drive_h: &[f64],
        drive_l: &[f64],
        aux_rad: &[f64],
    ) -> Vec<f64> {
        let frames = drive_v.len().min(drive_h.len());
        self.bank.reset();
        if let Some(ref mut f) = self.fdn {
            f.reset();
        }
        let mut out = vec![0.0_f64; frames];
        for t in 0..frames {
            self.bank.step_exact_simd(None);
            let (fv, fh) = (drive_v[t], drive_h[t]);
            let fl = drive_l.get(t).copied().unwrap_or(0.0);
            for m in 0..self.n_modes {
                if self.bank.is_mode_active(m) {
                    self.bank.p[m] += fv * self.bw_v[m] + fh * self.bw_h[m] + fl * self.bw_l[m];
                }
            }
            let mut y = aux_rad.get(t).copied().unwrap_or(0.0);
            if let Some(ref mut f) = self.fdn {
                let ((fl_out, fr_out), _) =
                    f.step_coupled_modal_bank(&mut self.bank, &self.coupled_modes);
                y += 0.5 * (fl_out + fr_out);
            }
            for m in 0..self.n_modes {
                y += self.bank.p[m] * self.modal_rad[m];
            }
            out[t] = y;
        }
        out
    }

    /// Runs 2-channel forward synthesis and exact reverse-mode BPTT given `loss_and_dy(y) -> (loss, dL/dy)`.
    pub fn forward_and_backward<L>(
        &mut self,
        drive_v: &[f64],
        drive_h: &[f64],
        loss_and_dy: L,
    ) -> (f64, BpttGradients)
    where
        L: FnOnce(&[f64]) -> (f64, Vec<f64>),
    {
        self.forward_and_backward_3ch_with_aux(drive_v, drive_h, &[], &[], loss_and_dy)
    }

    /// Runs 3-channel `(drive_v, drive_h, drive_l)` forward synthesis and exact reverse-mode BPTT.
    pub fn forward_and_backward_3ch<L>(
        &mut self,
        drive_v: &[f64],
        drive_h: &[f64],
        drive_l: &[f64],
        loss_and_dy: L,
    ) -> (f64, BpttGradients)
    where
        L: FnOnce(&[f64]) -> (f64, Vec<f64>),
    {
        self.forward_and_backward_3ch_with_aux(drive_v, drive_h, drive_l, &[], loss_and_dy)
    }

    /// Runs 3-channel `(drive_v, drive_h, drive_l)` + fixed `aux_rad` forward synthesis and exact
    /// reverse-mode BPTT.
    pub fn forward_and_backward_3ch_with_aux<L>(
        &mut self,
        drive_v: &[f64],
        drive_h: &[f64],
        drive_l: &[f64],
        aux_rad: &[f64],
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
            let fl = drive_l.get(t).copied().unwrap_or(0.0);
            for m in 0..nm {
                if self.bank.is_mode_active(m) {
                    self.bank.p[m] += fv * self.bw_v[m] + fh * self.bw_h[m] + fl * self.bw_l[m];
                }
            }

            let mut y = aux_rad.get(t).copied().unwrap_or(0.0);
            if let Some(ref mut f) = self.fdn {
                let fb = t * fc;
                let mut mix_tmp = [0.0_f64; MAX_FDN_CHANNELS];
                for ch in 0..fc {
                    let raw = f.buf[f.offsets[ch] + f.ptrs[ch]];
                    y_raw_hist[fb + ch] = raw;
                    mix_tmp[ch] = raw;
                    if let Some(&m_idx) = self.coupled_modes.get(ch)
                        && m_idx < nm
                        && self.bank.is_mode_active(m_idx)
                    {
                        vb_pre[fb + ch] = self.bank.p[m_idx];
                    }
                }
                apply_unitary_mixer(f.mixer, &mut mix_tmp[..fc]);
                wm_hist[fb..fb + fc].copy_from_slice(&mix_tmp[..fc]);
                let ((fl_out, fr_out), _) =
                    f.step_coupled_modal_bank(&mut self.bank, &self.coupled_modes);
                y += 0.5 * (fl_out + fr_out);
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
            drive_l,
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
        drive_l: &[f64],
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
            d_bw_l: vec![0.0; nm],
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
            let fl = drive_l.get(t).copied().unwrap_or(0.0);
            for m in 0..nm {
                if !self.bank.is_mode_active(m) {
                    adj_q[m] = 0.0;
                    adj_p[m] = 0.0;
                    continue;
                }
                let (ap, aq) = (adj_p[m], adj_q[m]);
                g.d_bw_v[m] += ap * fv;
                g.d_bw_h[m] += ap * fh;
                g.d_bw_l[m] += ap * fl;
                let (q0, p0) = (q_pre[mb + m], p_pre[mb + m]);
                let (aqq, aqp, apq, app) = (
                    self.bank.a_qq[m],
                    self.bank.a_qp[m],
                    self.bank.a_pq[m],
                    self.bank.a_pp[m],
                );
                if !self.bank.lossless_audit {
                    g.d_sigma[m] +=
                        -dt * (aq * (aqq * q0 + aqp * p0) + ap * (apq * q0 + app * p0));
                }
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
                && self.bank.is_mode_active(m_idx)
            {
                let vb = vb_pre[fb + ch];
                let (cs, sn) = (f.cos_port[ch], f.sin_port[ch]);
                let p_next = cs * vb + sn * wm;
                let w_pre = cs * wm - sn * vb;
                if !f.lossless_audit {
                    g.d_fdn_gain[ch] += awin * w_pre;
                }
                let awpre = awin * gain;
                let ap = adj_p[m_idx];
                g.d_fdn_phi[ch] += ap * w_pre - awpre * p_next;
                adj_p[m_idx] = ap * cs - awpre * sn;
                adj_wm[ch] = ap * sn + awpre * cs;
            } else {
                if !f.lossless_audit {
                    g.d_fdn_gain[ch] += awin * wm;
                }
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
        self.verify_central_fd_3ch(drive_v, drive_h, &[], eps, tol, loss_and_dy)
    }

    /// Verifies 3-channel analytical reverse-mode BPTT gradients (including `bw_l` when `drive_l`
    /// is non-empty) against central finite differences.
    pub fn verify_central_fd_3ch<L>(
        &self,
        drive_v: &[f64],
        drive_h: &[f64],
        drive_l: &[f64],
        eps: f64,
        tol: f64,
        loss_and_dy: L,
    ) -> BpttFdReport
    where
        L: Fn(&[f64]) -> (f64, Vec<f64>),
    {
        let mut base = self.clone();
        let (_, grads) =
            base.forward_and_backward_3ch(drive_v, drive_h, drive_l, |y| loss_and_dy(y));
        let mut chk = FdChecker::new(self, drive_v, drive_h, drive_l, eps, &loss_and_dy);
        let m = 0_usize;

        chk.run("sigma", m, grads.d_sigma[m], |mdl, s| {
            mdl.bank.sigma_s_inv[m] += s * eps;
            let _ = mdl.bank.prepare(mdl.sample_rate_hz);
        });
        chk.run("bw_v", m, grads.d_bw_v[m], |mdl, s| mdl.bw_v[m] += s * eps);
        chk.run("bw_h", m, grads.d_bw_h[m], |mdl, s| mdl.bw_h[m] += s * eps);
        if !drive_l.is_empty() {
            chk.run("bw_l", m, grads.d_bw_l[m], |mdl, s| mdl.bw_l[m] += s * eps);
        }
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
    drive_l: &'a [f64],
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
        drive_l: &'a [f64],
        eps: f64,
        loss_and_dy: &'a L,
    ) -> Self {
        Self {
            model,
            drive_v,
            drive_h,
            drive_l,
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
        let (lp, _) =
            (self.loss_and_dy)(&mp.forward_3ch(self.drive_v, self.drive_h, self.drive_l));
        let mut mm = self.model.clone();
        perturb(&mut mm, -1.0);
        let (lm, _) =
            (self.loss_and_dy)(&mm.forward_3ch(self.drive_v, self.drive_h, self.drive_l));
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

/// Exact analytical differentiable Multi-Resolution STFT log-power + 10 ms RMS envelope loss.
///
/// Reuses [`Radix2Fft::complex_fft_in_place`] to compute both scalar loss and exact `dL / d(pred)`
/// with zero external autodiff dependencies. When `normalize_rms` is true, smooth RMS normalization
/// makes the loss invariant to overall scalar loudness while backpropagating exact chain-rule gradients.
pub fn mr_stft_envelope_loss_and_grad(
    pred: &[f64],
    target: &[f64],
    sample_rate_hz: f64,
    fft_sizes: &[usize],
    weight_envelope: f64,
    normalize_rms: bool,
) -> (f64, Vec<f64>) {
    mr_stft_envelope_loss_and_grad_band(
        pred,
        target,
        sample_rate_hz,
        fft_sizes,
        weight_envelope,
        0.0,
        normalize_rms,
        40.0,
    )
}

#[allow(clippy::too_many_arguments)]
fn mr_stft_envelope_loss_and_grad_band(
    pred: &[f64],
    target: &[f64],
    sample_rate_hz: f64,
    fft_sizes: &[usize],
    weight_envelope: f64,
    weight_attack_transient: f64,
    normalize_rms: bool,
    f_min_hz: f64,
) -> (f64, Vec<f64>) {
    let n = pred.len().min(target.len());
    if n == 0 {
        return (0.0, Vec::new());
    }
    let eps_rms = 1e-12_f64;
    let eps_pow = 1e-8_f64;

    let (p_norm, p_scale) = if normalize_rms {
        let ms = pred[..n].iter().map(|&v| v * v).sum::<f64>() / n as f64;
        let s = (ms + eps_rms).sqrt();
        (pred[..n].iter().map(|&v| v / s).collect::<Vec<f64>>(), s)
    } else {
        (pred[..n].to_vec(), 1.0)
    };
    let t_norm: Vec<f64> = if normalize_rms {
        let ms = target[..n].iter().map(|&v| v * v).sum::<f64>() / n as f64;
        let s = (ms + eps_rms).sqrt();
        target[..n].iter().map(|&v| v / s).collect()
    } else {
        target[..n].to_vec()
    };

    let mut loss = 0.0_f64;
    let mut grad_norm = vec![0.0_f64; n];

    let mut active_sizes: Vec<usize> = fft_sizes
        .iter()
        .copied()
        .filter(|&sz| sz >= 32 && sz.is_power_of_two() && sz <= n)
        .collect();
    if active_sizes.is_empty() && n >= 32 {
        let mut sz = 32_usize;
        while sz * 2 <= n {
            sz *= 2;
        }
        active_sizes.push(sz);
    }

    let n_scales = active_sizes.len().max(1) as f64;
    for sz in active_sizes {
        let hop = (sz / 4).max(1);
        let plan = Radix2Fft::new(sz);
        let (win, _) = periodic_hann(sz);
        let n_bins = sz / 2 + 1;
        let n_frames = (n - sz) / hop + 1;
        let sr_eff = sample_rate_hz.max(1.0);
        let f_max_perceptual = (0.38 * sr_eff).min(16_000.0);
        // Glasberg & Moore (1990) ERB perceptual density weighting (`dERB/df ~ 1/(f + 228.8 Hz)`)
        // across the audible band `[40 Hz, min(0.38*sr, 16 kHz)]` so multi-resolution STFT
        // gradients weight musical octaves equally rather than devoting 67% to >8 kHz air/noise.
        let f_min_perceptual = f_min_hz.clamp(20.0, 0.25 * sr_eff);
        let mut bin_weights = vec![0.0_f64; n_bins];
        let mut w_sum = 0.0_f64;
        for (k, w) in bin_weights.iter_mut().enumerate() {
            let f_hz = (k as f64) * sr_eff / (sz as f64);
            if f_hz >= f_min_perceptual && f_hz <= f_max_perceptual {
                let wk = 1.0 / (f_hz + 228.8);
                *w = wk;
                w_sum += wk;
            }
        }
        if w_sum > 0.0 {
            let norm = 1.0 / (n_scales * (n_frames as f64) * w_sum);
            for w in &mut bin_weights {
                *w *= norm;
            }
        } else {
            let uniform = 1.0 / (n_scales * (n_frames * n_bins) as f64);
            bin_weights.fill(uniform);
        }

        let mut p_re = vec![0.0_f64; sz];
        let mut p_im = vec![0.0_f64; sz];
        let mut t_re = vec![0.0_f64; sz];
        let mut t_im = vec![0.0_f64; sz];
        let mut g_re = vec![0.0_f64; sz];
        let mut g_im = vec![0.0_f64; sz];

        for f in 0..n_frames {
            let start = f * hop;
            for i in 0..sz {
                let w = win[i];
                p_re[i] = p_norm[start + i] * w;
                p_im[i] = 0.0;
                t_re[i] = t_norm[start + i] * w;
                t_im[i] = 0.0;
            }
            plan.complex_fft_in_place(&mut p_re, &mut p_im);
            plan.complex_fft_in_place(&mut t_re, &mut t_im);

            g_re.fill(0.0);
            g_im.fill(0.0);
            for k in 0..n_bins {
                let coeff = bin_weights[k];
                if coeff <= 0.0 {
                    continue;
                }
                let pp = p_re[k] * p_re[k] + p_im[k] * p_im[k];
                let pt = t_re[k] * t_re[k] + t_im[k] * t_im[k];
                let diff = (pp + eps_pow).ln() - (pt + eps_pow).ln();
                loss += 0.5 * coeff * diff * diff;
                let d_pp = coeff * diff / (pp + eps_pow);
                let gr = 2.0 * d_pp * p_re[k];
                let gi = 2.0 * d_pp * p_im[k];
                if k == 0 || k == sz / 2 {
                    g_re[k] = gr;
                    g_im[k] = 0.0;
                } else {
                    g_re[k] = 0.5 * gr;
                    g_im[k] = -0.5 * gi;
                    g_re[sz - k] = 0.5 * gr;
                    g_im[sz - k] = 0.5 * gi;
                }
            }
            // Conjugate-symmetric forward FFT yields exact dL / d(windowed_frame) in g_re.
            plan.complex_fft_in_place(&mut g_re, &mut g_im);
            for i in 0..sz {
                grad_norm[start + i] += win[i] * g_re[i];
            }
        }
    }

    if weight_envelope > 0.0 && n >= 16 {
        let win_len = ((0.010 * sample_rate_hz.max(1.0)).round() as usize)
            .clamp(16, n)
            .min(n);
        let hop = (win_len / 2).max(8);
        let n_env = (n - win_len) / hop + 1;
        let coeff = weight_envelope / n_env as f64;
        let inv_w = 1.0 / win_len as f64;
        for f in 0..n_env {
            let start = f * hop;
            let ep = p_norm[start..start + win_len]
                .iter()
                .map(|&v| v * v)
                .sum::<f64>()
                * inv_w;
            let et = t_norm[start..start + win_len]
                .iter()
                .map(|&v| v * v)
                .sum::<f64>()
                * inv_w;
            let diff = (ep + eps_pow).ln() - (et + eps_pow).ln();
            loss += 0.5 * coeff * diff * diff;
            let scale = coeff * diff / (ep + eps_pow) * (2.0 * inv_w);
            for i in 0..win_len {
                grad_norm[start + i] += scale * p_norm[start + i];
            }
        }
    }

    // Target-onset-weighted short-window (0..60 ms) HF transient STFT loss:
    // weights depend strictly on `target` (constant w.r.t. `pred`), keeping reverse-mode
    // BPTT gradients 100% exact while preventing Stage-2 from muting 15-40 ms attack chimes/plucks.
    if weight_attack_transient > 0.0 && n >= 256 {
        let sz = 256_usize;
        let hop = 64_usize;
        let plan = Radix2Fft::new(sz);
        let (win, _) = periodic_hann(sz);
        let n_bins = sz / 2 + 1;
        let n_frames = (n - sz) / hop + 1;
        let sr_eff = sample_rate_hz.max(1.0);
        let f_lo = 500.0_f64.max(f_min_hz);
        let f_hi = (0.38 * sr_eff).min(14_000.0);

        let mut hf_bins = Vec::new();
        for k in 0..n_bins {
            let f_hz = (k as f64) * sr_eff / (sz as f64);
            if f_hz >= f_lo && f_hz <= f_hi {
                hf_bins.push(k);
            }
        }
        if !hf_bins.is_empty() && n_frames >= 2 {
            let mut t_re = vec![0.0_f64; sz];
            let mut t_im = vec![0.0_f64; sz];
            let mut t_pow_all = vec![0.0_f64; n_frames * n_bins];
            let mut frame_log_e = vec![0.0_f64; n_frames];
            for (f, log_e_slot) in frame_log_e.iter_mut().enumerate() {
                let start = f * hop;
                for i in 0..sz {
                    t_re[i] = t_norm[start + i] * win[i];
                    t_im[i] = 0.0;
                }
                plan.complex_fft_in_place(&mut t_re, &mut t_im);
                let mut e_hf = 0.0_f64;
                let row_off = f * n_bins;
                for k in 0..n_bins {
                    let pt = t_re[k] * t_re[k] + t_im[k] * t_im[k];
                    t_pow_all[row_off + k] = pt;
                }
                for &k in &hf_bins {
                    e_hf += t_pow_all[row_off + k];
                }
                *log_e_slot = (e_hf + eps_pow).ln();
            }

            // Causal 60 ms forward onset envelope derived solely from target positive energy rise.
            let hop_s = hop as f64 / sr_eff;
            let decay_frames = ((0.060 / hop_s).round() as usize).clamp(4, 96);
            let tau_frames = (0.025 / hop_s).max(1.0);
            let mut onset_imp = vec![0.0_f64; n_frames];
            onset_imp[0] = (frame_log_e[0] - (-12.0)).max(0.0);
            for f in 1..n_frames {
                onset_imp[f] = (frame_log_e[f] - frame_log_e[f - 1]).max(0.0);
            }
            let mut w_att = vec![0.0_f64; n_frames];
            for f in 0..n_frames {
                let imp = onset_imp[f];
                if imp <= 0.0 {
                    continue;
                }
                let end_d = (f + decay_frames).min(n_frames);
                for (df, slot) in w_att[f..end_d].iter_mut().enumerate() {
                    *slot += imp * (-(df as f64) / tau_frames).exp();
                }
            }
            let w_sum: f64 = w_att.iter().sum();
            if w_sum > 1e-9 {
                let inv_scale = weight_attack_transient / (w_sum * hf_bins.len() as f64);
                let mut p_re = vec![0.0_f64; sz];
                let mut p_im = vec![0.0_f64; sz];
                let mut g_re = vec![0.0_f64; sz];
                let mut g_im = vec![0.0_f64; sz];
                for (f, &w_raw) in w_att.iter().enumerate() {
                    let wf = w_raw * inv_scale;
                    if wf <= 0.0 {
                        continue;
                    }
                    let start = f * hop;
                    for i in 0..sz {
                        p_re[i] = p_norm[start + i] * win[i];
                        p_im[i] = 0.0;
                    }
                    plan.complex_fft_in_place(&mut p_re, &mut p_im);
                    g_re.fill(0.0);
                    g_im.fill(0.0);
                    let row_off = f * n_bins;
                    for &k in &hf_bins {
                        let pp = p_re[k] * p_re[k] + p_im[k] * p_im[k];
                        let pt = t_pow_all[row_off + k];
                        let diff = (pp + eps_pow).ln() - (pt + eps_pow).ln();
                        loss += 0.5 * wf * diff * diff;
                        let d_pp = wf * diff / (pp + eps_pow);
                        let gr = 2.0 * d_pp * p_re[k];
                        let gi = 2.0 * d_pp * p_im[k];
                        if k == 0 || k == sz / 2 {
                            g_re[k] = gr;
                            g_im[k] = 0.0;
                        } else {
                            g_re[k] = 0.5 * gr;
                            g_im[k] = -0.5 * gi;
                            g_re[sz - k] = 0.5 * gr;
                            g_im[sz - k] = 0.5 * gi;
                        }
                    }
                    plan.complex_fft_in_place(&mut g_re, &mut g_im);
                    for i in 0..sz {
                        grad_norm[start + i] += win[i] * g_re[i];
                    }
                }
            }
        }
    }

    let grad = if normalize_rms {
        let dot_mean = grad_norm
            .iter()
            .zip(&p_norm)
            .map(|(&g, &y)| g * y)
            .sum::<f64>()
            / n as f64;
        let inv_s = 1.0 / p_scale;
        grad_norm
            .iter()
            .zip(&p_norm)
            .map(|(&g, &y)| (g - y * dot_mean) * inv_s)
            .collect()
    } else {
        grad_norm
    };

    (loss, grad)
}

/// Configuration for [`Stage2BodyBpttCalibrator`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stage2BpttConfig {
    /// Number of Adam BPTT optimization steps (default `80`).
    pub steps: usize,
    /// Adam learning rate (default `0.03`).
    pub learning_rate: f64,
    /// Adam first-moment decay (default `0.9`).
    pub beta1: f64,
    /// Adam second-moment decay (default `0.999`).
    pub beta2: f64,
    /// Gentle L2 regularization weight toward zero-deviation latent coordinates (default `1e-4`).
    pub l2_reg: f64,
    /// Multi-resolution STFT FFT sizes for differentiable spectral matching.
    pub fft_sizes: Vec<usize>,
    /// Weight on differentiable 10 ms RMS log-energy envelope loss (default `0.5`).
    pub weight_envelope: f64,
    /// Weight on differentiable `0..60 ms` target-onset-weighted HF transient STFT loss (default `0.35`).
    #[serde(default = "default_bptt_weight_attack_transient")]
    pub weight_attack_transient: f64,
    /// Smoothly RMS-normalize candidate and target before spectral/envelope loss (default `true`).
    pub normalize_rms: bool,
    /// Symmetric clamp on latent Stage-2 coordinates during Adam updates (default `6.0`).
    pub latent_bound: f64,
}

const fn default_bptt_weight_attack_transient() -> f64 {
    0.35
}

impl Default for Stage2BpttConfig {
    fn default() -> Self {
        Self {
            steps: 80,
            learning_rate: 0.03,
            beta1: 0.9,
            beta2: 0.999,
            l2_reg: 1e-4,
            fft_sizes: vec![256, 512, 1024],
            weight_envelope: 0.5,
            weight_attack_transient: default_bptt_weight_attack_transient(),
            normalize_rms: true,
            latent_bound: 6.0,
        }
    }
}

/// Result summary emitted by [`Stage2BodyBpttCalibrator::optimize`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stage2BpttResult {
    /// Best strictly passive Stage-2 vibroacoustic preset discovered.
    pub preset: PassiveBodyBpttPreset,
    /// Objective loss before optimization (at initial preset).
    pub initial_loss: f64,
    /// Best objective loss reached during Adam BPTT optimization.
    pub final_loss: f64,
    /// Loss trajectory recorded at each BPTT step.
    pub loss_history: Vec<f64>,
    /// Wall-clock optimization duration in seconds.
    pub wall_time_s: f64,
}

/// Single time-window training slice for multi-register Stage-2 BPTT optimization.
#[derive(Clone, Copy, Debug)]
pub struct Stage2BpttWindow<'a> {
    /// Vertical bridge drive impulses (`N * s`).
    pub drive_v: &'a [f64],
    /// Horizontal bridge drive impulses (`N * s`).
    pub drive_h: &'a [f64],
    /// Longitudinal rosin-friction bridge impulses (`N * s`, optional empty slice).
    pub drive_l: &'a [f64],
    /// Optional fixed additive auxiliary radiation (e.g. Helmholtz `A_0` monopole radiation).
    pub aux_rad: &'a [f64],
    /// Target mono audio slice matching the drive window.
    pub target: &'a [f64],
}

/// Reusable Stage-2 reverse-mode BPTT calibrator uniting [`PassiveBodyBpttPreset`],
/// [`ModalFdnBpttModel`], multi-resolution STFT+envelope adjoints, and [`AdamOptimizer`].
#[derive(Clone, Debug)]
pub struct Stage2BodyBpttCalibrator {
    /// Physical SI baseline around which Stage-2 operators modulate.
    pub baseline: PassiveBodyBaseline,
    /// Optional SI baseline longitudinal bridge admittance (`[n_modes]`) for 3-channel rosin coupling.
    pub base_bw_l: Option<Vec<f64>>,
    /// Differentiable modal + FDN forward/adjoint body engine.
    pub model: ModalFdnBpttModel,
    /// Optimization hyperparameters.
    pub config: Stage2BpttConfig,
}

impl Stage2BodyBpttCalibrator {
    /// Constructs a Stage-2 BPTT calibrator from a differentiable body model and its SI baseline.
    pub fn new(
        model: ModalFdnBpttModel,
        baseline: PassiveBodyBaseline,
        config: Stage2BpttConfig,
    ) -> Result<Self, &'static str> {
        if baseline.n_modes() != model.n_modes {
            return Err("Stage2BodyBpttCalibrator baseline n_modes must match model.n_modes");
        }
        let model_fc = model.fdn.as_ref().map_or(0, |f| f.channels);
        if baseline.fdn_channels() != model_fc {
            return Err("Stage2BodyBpttCalibrator baseline fdn_channels must match model FDN");
        }
        Ok(Self {
            baseline,
            base_bw_l: None,
            model,
            config,
        })
    }

    /// Attaches the SI baseline longitudinal bridge admittance vector `[n_modes]` for 3-channel BPTT.
    pub fn with_longitudinal_baseline(mut self, bw_l: Vec<f64>) -> Result<Self, &'static str> {
        if bw_l.len() != self.model.n_modes {
            return Err("longitudinal baseline length must match model.n_modes");
        }
        self.model.bw_l = bw_l.clone();
        self.base_bw_l = Some(bw_l);
        Ok(self)
    }

    /// Evaluates regularized MR-STFT + envelope loss and analytical preset gradients in one pass.
    pub fn loss_and_preset_grad(
        &mut self,
        preset: &PassiveBodyBpttPreset,
        drive_v: &[f64],
        drive_h: &[f64],
        target: &[f64],
    ) -> Result<(f64, Vec<f64>), &'static str> {
        self.loss_and_preset_grad_3ch(preset, drive_v, drive_h, &[], target)
    }

    /// Evaluates 3-channel `(drive_v, drive_h, drive_l)` regularized MR-STFT + envelope loss and
    /// exact analytical preset gradients including longitudinal rosin-bridge admittance pullback.
    pub fn loss_and_preset_grad_3ch(
        &mut self,
        preset: &PassiveBodyBpttPreset,
        drive_v: &[f64],
        drive_h: &[f64],
        drive_l: &[f64],
        target: &[f64],
    ) -> Result<(f64, Vec<f64>), &'static str> {
        let win = Stage2BpttWindow {
            drive_v,
            drive_h,
            drive_l,
            aux_rad: &[],
            target,
        };
        self.loss_and_preset_grad_windows(preset, &[win])
    }

    /// Evaluates mean regularized MR-STFT + envelope loss and exact analytical preset gradients
    /// across one or more [`Stage2BpttWindow`] slices (e.g., spanning low, mid, and high registers
    /// with live Helmholtz `A_0` auxiliary radiation).
    pub fn loss_and_preset_grad_windows(
        &mut self,
        preset: &PassiveBodyBpttPreset,
        windows: &[Stage2BpttWindow<'_>],
    ) -> Result<(f64, Vec<f64>), &'static str> {
        if windows.is_empty() {
            return Err("Stage2BodyBpttCalibrator requires at least one training window");
        }
        self.model
            .apply_bptt_preset_with_long(preset, &self.baseline, self.base_bw_l.as_deref())?;
        let sr = self.model.sample_rate_hz;
        let fft_sizes = &self.config.fft_sizes;
        let w_env = self.config.weight_envelope;
        let w_att = self.config.weight_attack_transient;
        let norm_rms = self.config.normalize_rms;
        let f_min_loss = preset.bounds.f_min_hz.clamp(40.0, 400.0);
        let flat = preset.to_flat_vec();
        let mut flat_g = vec![0.0_f64; flat.len()];
        let mut spec_loss = 0.0_f64;
        let inv_w = 1.0 / windows.len() as f64;

        // When optimizing multiple register windows with RMS normalization, use ONE shared
        // global RMS scale across all windows so low/mid/high register loudness balance is
        // preserved and backpropagated with exact chain-rule gradients.
        let use_shared_rms = norm_rms && windows.len() > 1;
        let (shared_p_scale, shared_t_scale, shared_dot_mean, pre_win_grads) = if use_shared_rms {
            let mut preds = Vec::with_capacity(windows.len());
            let mut p_sq_sum = 0.0_f64;
            let mut t_sq_sum = 0.0_f64;
            let mut total_n = 0_usize;
            for win in windows {
                let y = self.model.forward_3ch_with_aux(
                    win.drive_v,
                    win.drive_h,
                    win.drive_l,
                    win.aux_rad,
                );
                let n = y.len().min(win.target.len());
                p_sq_sum += y[..n].iter().map(|&v| v * v).sum::<f64>();
                t_sq_sum += win.target[..n].iter().map(|&v| v * v).sum::<f64>();
                total_n += n;
                preds.push(y);
            }
            let eps_rms = 1e-12_f64;
            let n_f = total_n.max(1) as f64;
            let p_scale = (p_sq_sum / n_f + eps_rms).sqrt();
            let t_scale = (t_sq_sum / n_f + eps_rms).sqrt();
            let mut dot_sum = 0.0_f64;
            let mut per_win = Vec::with_capacity(windows.len());
            for (win, y) in windows.iter().zip(preds.iter()) {
                let n = y.len().min(win.target.len());
                let y_norm: Vec<f64> = y[..n].iter().map(|&v| v / p_scale).collect();
                let t_norm: Vec<f64> = win.target[..n].iter().map(|&v| v / t_scale).collect();
                let (w_loss, g_norm) = mr_stft_envelope_loss_and_grad_band(
                    &y_norm,
                    &t_norm,
                    sr,
                    fft_sizes,
                    w_env,
                    w_att,
                    false,
                    f_min_loss,
                );
                spec_loss += inv_w * w_loss;
                for (&gn, &yn) in g_norm.iter().zip(&y_norm) {
                    dot_sum += inv_w * gn * yn;
                }
                per_win.push((y_norm, g_norm));
            }
            (p_scale, t_scale, dot_sum / n_f, Some(per_win))
        } else {
            (1.0, 1.0, 0.0, None)
        };
        let _ = shared_t_scale;

        for (wi, win) in windows.iter().enumerate() {
            let (win_loss, raw_g) = if let Some(ref pre) = pre_win_grads {
                let (ref y_norm, ref g_norm) = pre[wi];
                let inv_s = 1.0 / shared_p_scale;
                let dl_dy: Vec<f64> = g_norm
                    .iter()
                    .zip(y_norm)
                    .map(|(&gn, &yn)| (inv_w * gn - yn * shared_dot_mean) * inv_s)
                    .collect();
                let (_, rg) = self.model.forward_and_backward_3ch_with_aux(
                    win.drive_v,
                    win.drive_h,
                    win.drive_l,
                    win.aux_rad,
                    |_| (0.0, dl_dy),
                );
                (0.0, rg)
            } else {
                self.model.forward_and_backward_3ch_with_aux(
                    win.drive_v,
                    win.drive_h,
                    win.drive_l,
                    win.aux_rad,
                    |y| {
                        mr_stft_envelope_loss_and_grad_band(
                            y, win.target, sr, fft_sizes, w_env, w_att, norm_rms, f_min_loss,
                        )
                    },
                )
            };
            let (d_bw_v_eff, d_bw_h_eff) = if let Some(ref bl) = self.base_bw_l {
                let nm = self
                    .baseline
                    .n_modes()
                    .min(bl.len())
                    .min(raw_g.d_bw_l.len());
                let mut dv = raw_g.d_bw_v.clone();
                let mut dh = raw_g.d_bw_h.clone();
                for m in 0..nm {
                    let contrib = raw_g.d_bw_l[m] * bl[m];
                    if contrib == 0.0 {
                        continue;
                    }
                    if self.baseline.bw_v[m].abs() > 1e-12 {
                        dv[m] += contrib / self.baseline.bw_v[m];
                    } else if self.baseline.bw_h[m].abs() > 1e-12 {
                        dh[m] += contrib / self.baseline.bw_h[m];
                    }
                }
                (dv, dh)
            } else {
                (raw_g.d_bw_v.clone(), raw_g.d_bw_h.clone())
            };
            let p_grad = preset.pullback_gradients(
                &self.baseline,
                &raw_g.d_sigma,
                &d_bw_v_eff,
                &d_bw_h_eff,
                &raw_g.d_modal_rad,
                &raw_g.d_fdn_phi,
                &raw_g.d_fdn_gain,
                &raw_g.d_fdn_rad,
            );
            let win_flat = p_grad.to_flat_vec();
            let g_scale = if use_shared_rms { 1.0 } else { inv_w };
            if !use_shared_rms {
                spec_loss += inv_w * win_loss;
            }
            for (dst, &g) in flat_g.iter_mut().zip(&win_flat) {
                *dst += g_scale * g;
            }
        }
        let mut reg_loss = 0.0_f64;
        if self.config.l2_reg > 0.0 {
            let l2 = self.config.l2_reg;
            for (g, &x) in flat_g.iter_mut().zip(&flat) {
                reg_loss += 0.5 * l2 * x * x;
                *g += l2 * x;
            }
            // First-difference Tikhonov smoothness prior along log-frequency knots
            // (`damp_knots`, `admittance_knots`, `rad_gain_knots`) so BPTT learns smooth
            // wooden vibroacoustic transfer curves rather than narrowband comb cliffs.
            let n_k = preset.damp_knots.len();
            if n_k >= 2 && flat.len() >= 3 * n_k {
                let sm = 8.0 * l2;
                for block in 0..3 {
                    let base = block * n_k;
                    for i in 0..(n_k - 1) {
                        let d = flat[base + i + 1] - flat[base + i];
                        reg_loss += 0.5 * sm * d * d;
                        flat_g[base + i] -= sm * d;
                        flat_g[base + i + 1] += sm * d;
                    }
                }
            }
        }
        Ok((spec_loss + reg_loss, flat_g))
    }

    /// Verifies end-to-end analytical gradients of [`PassiveBodyBpttPreset`] through
    /// [`ModalFdnBpttModel`] and [`mr_stft_envelope_loss_and_grad`] against central finite differences.
    pub fn verify_preset_central_fd(
        &self,
        preset: &PassiveBodyBpttPreset,
        drive_v: &[f64],
        drive_h: &[f64],
        target: &[f64],
        eps: f64,
        tol: f64,
    ) -> Result<BpttFdReport, &'static str> {
        self.verify_preset_central_fd_3ch(preset, drive_v, drive_h, &[], target, eps, tol)
    }

    /// Verifies 3-channel `(drive_v, drive_h, drive_l)` end-to-end analytical gradients of
    /// [`PassiveBodyBpttPreset`] against central finite differences.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_preset_central_fd_3ch(
        &self,
        preset: &PassiveBodyBpttPreset,
        drive_v: &[f64],
        drive_h: &[f64],
        drive_l: &[f64],
        target: &[f64],
        eps: f64,
        tol: f64,
    ) -> Result<BpttFdReport, &'static str> {
        let win = Stage2BpttWindow {
            drive_v,
            drive_h,
            drive_l,
            aux_rad: &[],
            target,
        };
        self.verify_preset_central_fd_windows(preset, &[win], eps, tol)
    }

    /// Verifies multi-window / auxiliary-radiation end-to-end analytical gradients of
    /// [`PassiveBodyBpttPreset`] against central finite differences.
    pub fn verify_preset_central_fd_windows(
        &self,
        preset: &PassiveBodyBpttPreset,
        windows: &[Stage2BpttWindow<'_>],
        eps: f64,
        tol: f64,
    ) -> Result<BpttFdReport, &'static str> {
        let mut work = self.clone();
        let (_, an_flat) = work.loss_and_preset_grad_windows(preset, windows)?;
        let base_flat = preset.to_flat_vec();

        let nf = preset.damp_knots.len();
        let np = preset.rad_parity_knots.len();
        let fc = preset.fdn_phi_logits.len();
        let pick_strongest = |start: usize, len: usize| -> usize {
            let mut best = 0_usize;
            let mut best_abs = -1.0_f64;
            for i in 0..len {
                let v = an_flat[start + i].abs();
                if v > best_abs {
                    best_abs = v;
                    best = i;
                }
            }
            best
        };
        let i_damp = pick_strongest(0, nf);
        let i_adm = pick_strongest(nf, nf);
        let i_rad = pick_strongest(2 * nf, nf);
        let mut probe_specs: Vec<(&str, usize, usize)> = vec![
            ("damp_knots", i_damp, i_damp),
            ("admittance_knots", i_adm, nf + i_adm),
            ("rad_gain_knots", i_rad, 2 * nf + i_rad),
        ];
        let mut off = 3 * nf;
        if np > 0 {
            let i_par = pick_strongest(off, np);
            probe_specs.push(("rad_parity_knots", i_par, off + i_par));
            off += np;
        }
        if fc > 0 {
            let i_phi = pick_strongest(off, fc);
            let i_gain = pick_strongest(off + fc, fc);
            let i_frad = pick_strongest(off + 2 * fc, fc);
            probe_specs.push(("fdn_phi_logits", i_phi, off + i_phi));
            probe_specs.push(("fdn_gain_logits", i_gain, off + fc + i_gain));
            probe_specs.push(("fdn_rad_log", i_frad, off + 2 * fc + i_frad));
        }

        let g_inf = an_flat
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let floor = (1e-3 * g_inf).max(1e-8);
        let mut checks = Vec::with_capacity(probe_specs.len());
        let mut max_rel_err = 0.0_f64;
        for (group, idx, flat_idx) in probe_specs {
            let mut p_plus = preset.clone();
            let mut f_plus = base_flat.clone();
            f_plus[flat_idx] += eps;
            p_plus.copy_from_flat_slice(&f_plus)?;
            let (lp, _) = work.loss_and_preset_grad_windows(&p_plus, windows)?;

            let mut p_minus = preset.clone();
            let mut f_minus = base_flat.clone();
            f_minus[flat_idx] -= eps;
            p_minus.copy_from_flat_slice(&f_minus)?;
            let (lm, _) = work.loss_and_preset_grad_windows(&p_minus, windows)?;

            let an = an_flat[flat_idx];
            let fd = (lp - lm) / (2.0 * eps);
            let rel_err = (an - fd).abs() / an.abs().max(fd.abs()).max(floor);
            max_rel_err = max_rel_err.max(rel_err);
            checks.push(BpttFdCheck {
                group: group.into(),
                index: idx,
                analytical: an,
                central_fd: fd,
                rel_err,
            });
        }
        Ok(BpttFdReport {
            max_rel_err,
            passed: max_rel_err.is_finite() && max_rel_err < tol,
            checks,
        })
    }

    /// Runs 2-channel Adam reverse-mode BPTT optimization over `init_preset`, guaranteeing every
    /// evaluated and returned preset remains strictly passive.
    pub fn optimize(
        &mut self,
        init_preset: &PassiveBodyBpttPreset,
        drive_v: &[f64],
        drive_h: &[f64],
        target: &[f64],
    ) -> Result<Stage2BpttResult, String> {
        self.optimize_3ch(init_preset, drive_v, drive_h, &[], target)
    }

    /// Runs 3-channel `(drive_v, drive_h, drive_l)` Adam reverse-mode BPTT optimization over
    /// `init_preset`, guaranteeing every evaluated and returned preset remains strictly passive.
    pub fn optimize_3ch(
        &mut self,
        init_preset: &PassiveBodyBpttPreset,
        drive_v: &[f64],
        drive_h: &[f64],
        drive_l: &[f64],
        target: &[f64],
    ) -> Result<Stage2BpttResult, String> {
        let win = Stage2BpttWindow {
            drive_v,
            drive_h,
            drive_l,
            aux_rad: &[],
            target,
        };
        self.optimize_windows(init_preset, &[win])
    }

    /// Runs multi-window Adam reverse-mode BPTT optimization across `windows` (e.g., low/mid/high
    /// registers with live Helmholtz `A_0` auxiliary radiation), guaranteeing strict passivity.
    pub fn optimize_windows(
        &mut self,
        init_preset: &PassiveBodyBpttPreset,
        windows: &[Stage2BpttWindow<'_>],
    ) -> Result<Stage2BpttResult, String> {
        init_preset.validate().map_err(str::to_string)?;
        let t0 = Instant::now();
        let mut cur = init_preset.clone();
        let mut flat = cur.to_flat_vec();
        let mut adam = AdamOptimizer::new(flat.len(), self.config.beta1, self.config.beta2);
        let bound = self.config.latent_bound.abs().max(0.5);

        let mut best_preset = cur.clone();
        let mut best_loss = f64::INFINITY;
        let mut initial_loss = f64::INFINITY;
        let mut loss_history = Vec::with_capacity(self.config.steps + 1);

        for step in 0..=self.config.steps {
            let (loss, grad) = self
                .loss_and_preset_grad_windows(&cur, windows)
                .map_err(str::to_string)?;
            if step == 0 {
                initial_loss = loss;
            }
            if loss.is_finite() && loss < best_loss {
                best_loss = loss;
                best_preset = cur.clone();
            }
            loss_history.push(loss);
            if step < self.config.steps {
                adam.update(&mut flat, &grad, self.config.learning_rate, -bound, bound);
                cur.copy_from_flat_slice(&flat).map_err(str::to_string)?;
            }
        }

        // Leave self.model synchronized to the best discovered strictly-passive preset.
        self.model
            .apply_bptt_preset_with_long(&best_preset, &self.baseline, self.base_bw_l.as_deref())
            .map_err(str::to_string)?;
        best_preset.validate().map_err(str::to_string)?;

        Ok(Stage2BpttResult {
            preset: best_preset,
            initial_loss,
            final_loss: best_loss,
            loss_history,
            wall_time_s: t0.elapsed().as_secs_f64(),
        })
    }
}
