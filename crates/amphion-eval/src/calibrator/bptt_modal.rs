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
use amphion_core::instruments::{PassiveBodyBaseline, PassiveBodyBpttPreset, PassiveBodyOperators};
use amphion_core::phs::cavity_fdn::{MAX_FDN_CHANNELS, apply_unitary_mixer};
use amphion_core::phs::{
    FdnMixerKind, ModalBank, ModalBankSpec, ModalDiscretization, PassiveSubsystem, UnitaryFdnBank,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use std::time::Instant;

pub use super::cma_es::AdamOptimizer;

/// Persistent trajectory and scratch workspace reused across Stage-2 BPTT steps to eliminate
/// per-step heap allocations in forward recording, STFT loss/gradient evaluation, and reverse BPTT.
#[derive(Clone, Debug, Default)]
pub struct BpttWorkspace {
    q_step: Vec<f64>,
    p_step: Vec<f64>,
    vb_pre: Vec<f64>,
    y_raw_hist: Vec<f64>,
    wm_hist: Vec<f64>,
    p_post_coupled: Vec<f64>,
    out: Vec<f64>,
    active_f64: Vec<f64>,
    coupled_active: Vec<Option<usize>>,
    coupled_unique: Vec<usize>,
    is_coupled: Vec<bool>,
    adj_q: Vec<f64>,
    adj_p: Vec<f64>,
    adj_fdn: Vec<f64>,
    p_post_row: Vec<f64>,
    grads: BpttGradients,
}

#[derive(Clone, Debug, Default)]
struct LossScratch {
    p_norm: Vec<f64>,
    grad_norm: Vec<f64>,
    dl_dy: Vec<f64>,
    d_bw_v_eff: Vec<f64>,
    d_bw_h_eff: Vec<f64>,
    fft_scratch: FftScratch,
}

impl BpttWorkspace {
    /// Creates an empty workspace that lazily grows to the peak window dimensions.
    pub fn new() -> Self {
        Self::default()
    }

    fn prepare_forward(&mut self, model: &ModalFdnBpttModel, frames: usize) {
        let nm = model.n_modes;
        let fc = model.fdn.as_ref().map_or(0, |f| f.channels);
        let mn = frames * nm;
        let fn_len = frames * fc;
        self.q_step.resize(mn, 0.0);
        self.p_step.resize(mn, 0.0);
        self.vb_pre.resize(fn_len, 0.0);
        self.y_raw_hist.resize(fn_len, 0.0);
        self.wm_hist.resize(fn_len, 0.0);
        self.p_post_coupled.resize(fn_len, 0.0);
        self.out.resize(frames, 0.0);

        self.active_f64.resize(nm, 0.0);
        for (m, slot) in self.active_f64[..nm].iter_mut().enumerate() {
            *slot = if model.bank.is_mode_active(m) {
                1.0
            } else {
                0.0
            };
        }
        self.coupled_active.resize(fc, None);
        self.is_coupled.resize(nm, false);
        self.is_coupled[..nm].fill(false);
        self.coupled_unique.clear();
        for (ch, slot) in self.coupled_active[..fc].iter_mut().enumerate() {
            let entry = model
                .coupled_modes
                .get(ch)
                .copied()
                .filter(|&m| m < nm && model.bank.is_mode_active(m));
            *slot = entry;
            if let Some(m) = entry
                && !self.is_coupled[m]
            {
                self.is_coupled[m] = true;
                self.coupled_unique.push(m);
            }
        }
        self.coupled_unique.sort_unstable();
    }

    fn prepare_reverse(&mut self, model: &ModalFdnBpttModel) {
        let nm = model.n_modes;
        let fc = model.fdn.as_ref().map_or(0, |f| f.channels);
        let fdn_len = model.fdn.as_ref().map_or(0, |f| f.buf.len());
        self.adj_q.resize(nm, 0.0);
        self.adj_q[..nm].fill(0.0);
        self.adj_p.resize(nm, 0.0);
        self.adj_p[..nm].fill(0.0);
        self.adj_fdn.resize(fdn_len, 0.0);
        self.adj_fdn[..fdn_len].fill(0.0);
        if fc > 0 {
            self.p_post_row.resize(nm, 0.0);
        }

        resize_and_zero(&mut self.grads.d_sigma, nm);
        resize_and_zero(&mut self.grads.d_bw_v, nm);
        resize_and_zero(&mut self.grads.d_bw_h, nm);
        resize_and_zero(&mut self.grads.d_bw_l, nm);
        resize_and_zero(&mut self.grads.d_modal_rad, nm);
        resize_and_zero(&mut self.grads.d_fdn_phi, fc);
        resize_and_zero(&mut self.grads.d_fdn_gain, fc);
        resize_and_zero(&mut self.grads.d_fdn_rad, fc);
    }
}

#[inline]
fn resize_and_zero(buf: &mut Vec<f64>, len: usize) {
    buf.resize(len, 0.0);
    buf[..len].fill(0.0);
}

#[derive(Clone, Debug, Default)]
struct FftScratch {
    p_re: Vec<f64>,
    p_im: Vec<f64>,
    g_re: Vec<f64>,
    g_im: Vec<f64>,
}

impl FftScratch {
    fn ensure_size(&mut self, max_sz: usize) {
        if self.p_re.len() < max_sz {
            self.p_re.resize(max_sz, 0.0);
            self.p_im.resize(max_sz, 0.0);
            self.g_re.resize(max_sz, 0.0);
            self.g_im.resize(max_sz, 0.0);
        }
    }
}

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
        if !sample_rate_hz.is_finite() || sample_rate_hz < 48_000.0 {
            return Err("sample_rate_hz must be finite and at least 48000 Hz");
        }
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
                FdnMixerKind::Fwht64
                | FdnMixerKind::Fwht16
                | FdnMixerKind::GivensDiffGfdn8 { .. } => tbl.mixer_kind,
            };
            let mut fdn = UnitaryFdnBank::new(
                mixer,
                &delays,
                &rt60s,
                0.0,
                sample_rate_hz,
                sample_rate_hz.max(96_000.0),
            )?;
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
        self.apply_projected_ops_with_long(&ops, baseline, base_bw_l)
    }

    /// Applies pre-projected [`PassiveBodyOperators`] into this differentiable model in place.
    fn apply_projected_ops_with_long(
        &mut self,
        ops: &PassiveBodyOperators,
        baseline: &PassiveBodyBaseline,
        base_bw_l: Option<&[f64]>,
    ) -> Result<(), &'static str> {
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

    /// Runs 3-channel `(drive_v, drive_h, drive_l)` + fixed `aux_rad` forward synthesis and records
    /// the post-step trajectory into `ws` for a subsequent [`Self::reverse_from_recorded`] call
    /// without re-running the forward pass.
    pub fn forward_record(
        &mut self,
        drive_v: &[f64],
        drive_h: &[f64],
        drive_l: &[f64],
        aux_rad: &[f64],
        ws: &mut BpttWorkspace,
    ) -> usize {
        let frames = drive_v.len().min(drive_h.len());
        let nm = self.n_modes;
        let fc = self.fdn.as_ref().map_or(0, |f| f.channels);

        self.bank.reset();
        if let Some(ref mut f) = self.fdn {
            f.reset();
        }
        ws.prepare_forward(self, frames);

        let has_drive_l = !drive_l.is_empty();
        let has_aux = !aux_rad.is_empty();
        let bw_v = &self.bw_v[..nm];
        let bw_h = &self.bw_h[..nm];
        let bw_l = &self.bw_l[..nm];
        let modal_rad = &self.modal_rad[..nm];
        let active_f64 = &ws.active_f64[..nm];
        let coupled_active = &ws.coupled_active[..fc];
        let all_active = active_f64.iter().all(|&a| a == 1.0);

        let mut mix_tmp = [0.0_f64; MAX_FDN_CHANNELS];
        for t in 0..frames {
            self.bank.step_exact_simd(None);
            let mb = t * nm;
            ws.q_step[mb..mb + nm].copy_from_slice(&self.bank.q[..nm]);
            ws.p_step[mb..mb + nm].copy_from_slice(&self.bank.p[..nm]);

            let fv = drive_v[t];
            let fh = drive_h[t];
            let p_slice = &mut self.bank.p[..nm];
            if has_drive_l {
                let fl = drive_l.get(t).copied().unwrap_or(0.0);
                if all_active {
                    for m in 0..nm {
                        p_slice[m] += fv * bw_v[m] + fh * bw_h[m] + fl * bw_l[m];
                    }
                } else {
                    for m in 0..nm {
                        p_slice[m] += active_f64[m] * (fv * bw_v[m] + fh * bw_h[m] + fl * bw_l[m]);
                    }
                }
            } else if all_active {
                for m in 0..nm {
                    p_slice[m] += fv * bw_v[m] + fh * bw_h[m];
                }
            } else {
                for m in 0..nm {
                    p_slice[m] += active_f64[m] * (fv * bw_v[m] + fh * bw_h[m]);
                }
            }

            let mut y = if has_aux {
                aux_rad.get(t).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            if let Some(ref mut f) = self.fdn {
                let fb = t * fc;
                for ch in 0..fc {
                    let raw = f.buf[f.offsets[ch] + f.ptrs[ch]];
                    ws.y_raw_hist[fb + ch] = raw;
                    mix_tmp[ch] = raw;
                    ws.vb_pre[fb + ch] = match coupled_active[ch] {
                        Some(m_idx) => self.bank.p[m_idx],
                        None => 0.0,
                    };
                }
                apply_unitary_mixer(f.mixer, &mut mix_tmp[..fc]);
                ws.wm_hist[fb..fb + fc].copy_from_slice(&mix_tmp[..fc]);
                let ((fl_out, fr_out), _) =
                    f.step_coupled_modal_bank(&mut self.bank, &self.coupled_modes);
                for ch in 0..fc {
                    ws.p_post_coupled[fb + ch] = match coupled_active[ch] {
                        Some(m_idx) => self.bank.p[m_idx],
                        None => 0.0,
                    };
                }
                y += 0.5 * (fl_out + fr_out);
            }
            y += dot_f64_unrolled(&self.bank.p[..nm], modal_rad);
            ws.out[t] = y;
        }
        frames
    }

    /// Runs exact reverse-mode BPTT directly from the trajectory recorded into `ws` by
    /// [`Self::forward_record`], storing analytical gradients in `ws.grads`.
    ///
    /// Invariant: `self` must not be modified between `forward_record` and `reverse_from_recorded`.
    pub fn reverse_from_recorded(
        &self,
        frames: usize,
        drive_v: &[f64],
        drive_h: &[f64],
        drive_l: &[f64],
        dl_dy: &[f64],
        ws: &mut BpttWorkspace,
    ) {
        let nm = self.n_modes;
        let fc = self.fdn.as_ref().map_or(0, |f| f.channels);
        let dt = 1.0 / self.sample_rate_hz;
        ws.prepare_reverse(self);

        let has_drive_l = !drive_l.is_empty();
        let lossless = self.bank.lossless_audit;

        match (has_drive_l, lossless) {
            (false, false) => self.reverse_impl::<false, false>(
                frames, nm, fc, dt, drive_v, drive_h, drive_l, dl_dy, ws,
            ),
            (true, false) => self.reverse_impl::<true, false>(
                frames, nm, fc, dt, drive_v, drive_h, drive_l, dl_dy, ws,
            ),
            (false, true) => self.reverse_impl::<false, true>(
                frames, nm, fc, dt, drive_v, drive_h, drive_l, dl_dy, ws,
            ),
            (true, true) => self.reverse_impl::<true, true>(
                frames, nm, fc, dt, drive_v, drive_h, drive_l, dl_dy, ws,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reverse_uncoupled_tile<const HAS_DRIVE_L: bool, const LOSSLESS: bool>(
        t0: usize,
        t1: usize,
        nm: usize,
        is_coupled: &[bool],
        all_active: bool,
        active: &[f64],
        a_qq: &[f64],
        a_qp: &[f64],
        a_pq: &[f64],
        a_pp: &[f64],
        modal_rad: &[f64],
        drive_v: &[f64],
        drive_h: &[f64],
        drive_l: &[f64],
        dl_dy: &[f64],
        q_step: &[f64],
        p_step: &[f64],
        adj_q: &mut [f64],
        adj_p: &mut [f64],
        d_sigma: &mut [f64],
        d_bw_v: &mut [f64],
        d_bw_h: &mut [f64],
        d_bw_l: &mut [f64],
        d_modal_rad: &mut [f64],
    ) {
        // Process pairs of uncoupled modes across the L2-resident `[t0..t1]` block so all
        // adjoints, accumulators, and Cayley coefficients stay in registers with zero stores.
        let mut m = 0_usize;
        while m + 1 < nm {
            if !is_coupled[m] && !is_coupled[m + 1] {
                if !all_active && active[m] == 0.0 && active[m + 1] == 0.0 {
                    adj_q[m] = 0.0;
                    adj_q[m + 1] = 0.0;
                    adj_p[m] = 0.0;
                    adj_p[m + 1] = 0.0;
                    m += 2;
                    continue;
                }
                let i0 = m;
                let i1 = m + 1;
                let act0 = active[i0];
                let act1 = active[i1];
                let (cqq0, cqp0, cpq0, cpp0) = (a_qq[i0], a_qp[i0], a_pq[i0], a_pp[i0]);
                let (cqq1, cqp1, cpq1, cpp1) = (a_qq[i1], a_qp[i1], a_pq[i1], a_pp[i1]);
                let (mr0, mr1) = (modal_rad[i0], modal_rad[i1]);
                let (mut aq0, mut aq1) = (adj_q[i0], adj_q[i1]);
                let (mut ap0, mut ap1) = (adj_p[i0], adj_p[i1]);
                let (mut ds0, mut ds1) = (d_sigma[i0], d_sigma[i1]);
                let (mut dv0, mut dv1) = (d_bw_v[i0], d_bw_v[i1]);
                let (mut dh0, mut dh1) = (d_bw_h[i0], d_bw_h[i1]);
                let (mut dl0, mut dl1) = (d_bw_l[i0], d_bw_l[i1]);
                let (mut dm0, mut dm1) = (d_modal_rad[i0], d_modal_rad[i1]);

                for t in (t0..t1).rev() {
                    let gp = dl_dy.get(t).copied().unwrap_or(0.0);
                    let fv = drive_v[t];
                    let fh = drive_h[t];
                    let fl = if HAS_DRIVE_L {
                        drive_l.get(t).copied().unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    let idx = t * nm + i0;
                    let q0 = q_step[idx];
                    let q1 = q_step[idx + 1];
                    let p0 = p_step[idx];
                    let p1 = p_step[idx + 1];

                    dm0 += gp * p0;
                    dm1 += gp * p1;
                    let ap_a0 = if all_active {
                        ap0 + gp * mr0
                    } else {
                        (ap0 + gp * mr0) * act0
                    };
                    let ap_a1 = if all_active {
                        ap1 + gp * mr1
                    } else {
                        (ap1 + gp * mr1) * act1
                    };
                    let aq_a0 = if all_active { aq0 } else { aq0 * act0 };
                    let aq_a1 = if all_active { aq1 } else { aq1 * act1 };
                    dv0 += ap_a0 * fv;
                    dv1 += ap_a1 * fv;
                    dh0 += ap_a0 * fh;
                    dh1 += ap_a1 * fh;
                    if HAS_DRIVE_L {
                        dl0 += ap_a0 * fl;
                        dl1 += ap_a1 * fl;
                    }
                    if !LOSSLESS {
                        ds0 += aq_a0 * q0 + ap_a0 * p0;
                        ds1 += aq_a1 * q1 + ap_a1 * p1;
                    }
                    aq0 = cqq0 * aq_a0 + cpq0 * ap_a0;
                    aq1 = cqq1 * aq_a1 + cpq1 * ap_a1;
                    ap0 = cqp0 * aq_a0 + cpp0 * ap_a0;
                    ap1 = cqp1 * aq_a1 + cpp1 * ap_a1;
                }
                adj_q[i0] = aq0;
                adj_q[i1] = aq1;
                adj_p[i0] = ap0;
                adj_p[i1] = ap1;
                d_sigma[i0] = ds0;
                d_sigma[i1] = ds1;
                d_bw_v[i0] = dv0;
                d_bw_v[i1] = dv1;
                d_bw_h[i0] = dh0;
                d_bw_h[i1] = dh1;
                if HAS_DRIVE_L {
                    d_bw_l[i0] = dl0;
                    d_bw_l[i1] = dl1;
                }
                d_modal_rad[i0] = dm0;
                d_modal_rad[i1] = dm1;
                m += 2;
                continue;
            }
            if !is_coupled[m] {
                Self::reverse_uncoupled_single::<HAS_DRIVE_L, LOSSLESS>(
                    t0,
                    t1,
                    nm,
                    m,
                    active[m],
                    a_qq[m],
                    a_qp[m],
                    a_pq[m],
                    a_pp[m],
                    modal_rad[m],
                    drive_v,
                    drive_h,
                    drive_l,
                    dl_dy,
                    q_step,
                    p_step,
                    adj_q,
                    adj_p,
                    d_sigma,
                    d_bw_v,
                    d_bw_h,
                    d_bw_l,
                    d_modal_rad,
                );
            }
            m += 1;
        }
        if m < nm && !is_coupled[m] {
            Self::reverse_uncoupled_single::<HAS_DRIVE_L, LOSSLESS>(
                t0,
                t1,
                nm,
                m,
                active[m],
                a_qq[m],
                a_qp[m],
                a_pq[m],
                a_pp[m],
                modal_rad[m],
                drive_v,
                drive_h,
                drive_l,
                dl_dy,
                q_step,
                p_step,
                adj_q,
                adj_p,
                d_sigma,
                d_bw_v,
                d_bw_h,
                d_bw_l,
                d_modal_rad,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn reverse_uncoupled_single<const HAS_DRIVE_L: bool, const LOSSLESS: bool>(
        t0: usize,
        t1: usize,
        nm: usize,
        m: usize,
        act: f64,
        cqq: f64,
        cqp: f64,
        cpq: f64,
        cpp: f64,
        mr: f64,
        drive_v: &[f64],
        drive_h: &[f64],
        drive_l: &[f64],
        dl_dy: &[f64],
        q_step: &[f64],
        p_step: &[f64],
        adj_q: &mut [f64],
        adj_p: &mut [f64],
        d_sigma: &mut [f64],
        d_bw_v: &mut [f64],
        d_bw_h: &mut [f64],
        d_bw_l: &mut [f64],
        d_modal_rad: &mut [f64],
    ) {
        if act == 0.0 {
            adj_q[m] = 0.0;
            adj_p[m] = 0.0;
            return;
        }
        let mut aq = adj_q[m];
        let mut ap = adj_p[m];
        let mut ds = d_sigma[m];
        let mut dv = d_bw_v[m];
        let mut dh = d_bw_h[m];
        let mut dl = d_bw_l[m];
        let mut dm = d_modal_rad[m];
        for t in (t0..t1).rev() {
            let gp = dl_dy.get(t).copied().unwrap_or(0.0);
            let fv = drive_v[t];
            let fh = drive_h[t];
            let fl = if HAS_DRIVE_L {
                drive_l.get(t).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            let idx = t * nm + m;
            let q0 = q_step[idx];
            let p0 = p_step[idx];
            dm += gp * p0;
            let ap_a = (ap + gp * mr) * act;
            let aq_a = aq * act;
            dv += ap_a * fv;
            dh += ap_a * fh;
            if HAS_DRIVE_L {
                dl += ap_a * fl;
            }
            if !LOSSLESS {
                ds += aq_a * q0 + ap_a * p0;
            }
            aq = cqq * aq_a + cpq * ap_a;
            ap = cqp * aq_a + cpp * ap_a;
        }
        adj_q[m] = aq;
        adj_p[m] = ap;
        d_sigma[m] = ds;
        d_bw_v[m] = dv;
        d_bw_h[m] = dh;
        if HAS_DRIVE_L {
            d_bw_l[m] = dl;
        }
        d_modal_rad[m] = dm;
    }

    #[allow(clippy::too_many_arguments)]
    fn reverse_impl<const HAS_DRIVE_L: bool, const LOSSLESS: bool>(
        &self,
        frames: usize,
        nm: usize,
        fc: usize,
        dt: f64,
        drive_v: &[f64],
        drive_h: &[f64],
        drive_l: &[f64],
        dl_dy: &[f64],
        ws: &mut BpttWorkspace,
    ) {
        const T_BLK: usize = 64;
        let neg_dt = -dt;
        let active = &ws.active_f64[..nm];
        let coupled_active = &ws.coupled_active[..fc];
        let coupled_unique = &ws.coupled_unique;
        let is_coupled = &ws.is_coupled[..nm];
        let a_qq = &self.bank.a_qq[..nm];
        let a_qp = &self.bank.a_qp[..nm];
        let a_pq = &self.bank.a_pq[..nm];
        let a_pp = &self.bank.a_pp[..nm];
        let bw_v = &self.bw_v[..nm];
        let bw_h = &self.bw_h[..nm];
        let bw_l = &self.bw_l[..nm];
        let modal_rad = &self.modal_rad[..nm];
        let adj_q = &mut ws.adj_q[..nm];
        let adj_p = &mut ws.adj_p[..nm];
        let d_sigma = &mut ws.grads.d_sigma[..nm];
        let d_bw_v = &mut ws.grads.d_bw_v[..nm];
        let d_bw_h = &mut ws.grads.d_bw_h[..nm];
        let d_bw_l = &mut ws.grads.d_bw_l[..nm];
        let d_modal_rad = &mut ws.grads.d_modal_rad[..nm];
        let all_active = active.iter().all(|&a| a == 1.0);
        let has_uncoupled = coupled_unique.len() < nm;

        // Hoist `gp * drive` scalar sums for uncoupled modes out of the inner mode loop.
        let mut s_gv = 0.0_f64;
        let mut s_gh = 0.0_f64;
        let mut s_gl = 0.0_f64;

        if let Some(ref f) = self.fdn {
            let mut fdn_ptrs = [0_usize; MAX_FDN_CHANNELS];
            if frames > 0 {
                for ch in 0..fc {
                    fdn_ptrs[ch] = (frames - 1) % f.lens[ch];
                }
            }
            let p_post_row = &mut ws.p_post_row[..nm];
            let adj_fdn = &mut ws.adj_fdn[..f.buf.len()];
            let d_fdn_phi = &mut ws.grads.d_fdn_phi[..fc];
            let d_fdn_gain = &mut ws.grads.d_fdn_gain[..fc];
            let d_fdn_rad = &mut ws.grads.d_fdn_rad[..fc];

            // Process in L2-resident `[t0..t1]` blocks: coupled modes + FDN first (typically <= 16
            // modes regardless of index layout), then register-blocked uncoupled bulk.
            let mut t1 = frames;
            while t1 > 0 {
                let t0 = t1.saturating_sub(T_BLK);
                for t in (t0..t1).rev() {
                    let gp = dl_dy.get(t).copied().unwrap_or(0.0);
                    let fv = drive_v[t];
                    let fh = drive_h[t];
                    let fl = if HAS_DRIVE_L {
                        drive_l.get(t).copied().unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    if has_uncoupled {
                        s_gv += gp * fv;
                        s_gh += gp * fh;
                        if HAS_DRIVE_L {
                            s_gl += gp * fl;
                        }
                    }
                    let mb = t * nm;
                    let fb = t * fc;
                    let q_row = &ws.q_step[mb..mb + nm];
                    let p_row = &ws.p_step[mb..mb + nm];
                    let p_post_c = &ws.p_post_coupled[fb..fb + fc];

                    for ch in 0..fc {
                        if let Some(m_idx) = coupled_active[ch] {
                            p_post_row[m_idx] = p_post_c[ch];
                        }
                    }
                    for &m in coupled_unique {
                        d_modal_rad[m] += gp * p_post_row[m];
                        adj_p[m] += gp * modal_rad[m];
                    }

                    reverse_fdn_step_fast(
                        f,
                        coupled_active,
                        &mut fdn_ptrs[..fc],
                        gp,
                        &ws.vb_pre[fb..fb + fc],
                        &ws.y_raw_hist[fb..fb + fc],
                        &ws.wm_hist[fb..fb + fc],
                        adj_p,
                        adj_fdn,
                        d_fdn_phi,
                        d_fdn_gain,
                        d_fdn_rad,
                    );

                    for &m in coupled_unique {
                        let act = active[m];
                        let aq = adj_q[m] * act;
                        let ap = adj_p[m] * act;
                        d_bw_v[m] += ap * fv;
                        d_bw_h[m] += ap * fh;
                        if HAS_DRIVE_L {
                            d_bw_l[m] += ap * fl;
                        }
                        if !LOSSLESS {
                            d_sigma[m] += aq * q_row[m] + ap * p_row[m];
                        }
                        adj_q[m] = a_qq[m] * aq + a_pq[m] * ap;
                        adj_p[m] = a_qp[m] * aq + a_pp[m] * ap;
                    }
                }
                if has_uncoupled {
                    Self::reverse_uncoupled_tile::<HAS_DRIVE_L, LOSSLESS>(
                        t0,
                        t1,
                        nm,
                        is_coupled,
                        all_active,
                        active,
                        a_qq,
                        a_qp,
                        a_pq,
                        a_pp,
                        modal_rad,
                        drive_v,
                        drive_h,
                        drive_l,
                        dl_dy,
                        &ws.q_step,
                        &ws.p_step,
                        adj_q,
                        adj_p,
                        d_sigma,
                        d_bw_v,
                        d_bw_h,
                        d_bw_l,
                        d_modal_rad,
                    );
                }
                t1 = t0;
            }
        } else {
            let mut t1 = frames;
            while t1 > 0 {
                let t0 = t1.saturating_sub(T_BLK);
                for t in (t0..t1).rev() {
                    let gp = dl_dy.get(t).copied().unwrap_or(0.0);
                    s_gv += gp * drive_v[t];
                    s_gh += gp * drive_h[t];
                    if HAS_DRIVE_L {
                        s_gl += gp * drive_l.get(t).copied().unwrap_or(0.0);
                    }
                }
                Self::reverse_uncoupled_tile::<HAS_DRIVE_L, LOSSLESS>(
                    t0,
                    t1,
                    nm,
                    is_coupled,
                    all_active,
                    active,
                    a_qq,
                    a_qp,
                    a_pq,
                    a_pp,
                    modal_rad,
                    drive_v,
                    drive_h,
                    drive_l,
                    dl_dy,
                    &ws.q_step,
                    &ws.p_step,
                    adj_q,
                    adj_p,
                    d_sigma,
                    d_bw_v,
                    d_bw_h,
                    d_bw_l,
                    d_modal_rad,
                );
                t1 = t0;
            }
        }
        if has_uncoupled {
            for m in 0..nm {
                if !is_coupled[m] {
                    let drv_s = if HAS_DRIVE_L {
                        s_gv * bw_v[m] + s_gh * bw_h[m] + s_gl * bw_l[m]
                    } else {
                        s_gv * bw_v[m] + s_gh * bw_h[m]
                    };
                    d_modal_rad[m] += active[m] * drv_s;
                }
            }
        }
        if !LOSSLESS {
            for slot in d_sigma.iter_mut() {
                *slot *= neg_dt;
            }
        }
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
        let mut ws = BpttWorkspace::new();
        let frames = self.forward_record(drive_v, drive_h, drive_l, aux_rad, &mut ws);
        let (loss, dl_dy) = loss_and_dy(&ws.out[..frames]);
        self.reverse_from_recorded(frames, drive_v, drive_h, drive_l, &dl_dy, &mut ws);
        (loss, ws.grads)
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

        let sigma_eps = (eps * self.bank.sigma_s_inv[m].abs().max(1.0) * 10.0).min(1e-3);
        chk.run_with_eps("sigma", m, grads.d_sigma[m], sigma_eps, |mdl, s| {
            mdl.bank.sigma_s_inv[m] += s * sigma_eps;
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

#[inline]
fn dot_f64_unrolled(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let chunks = n / 4;
    for i in 0..chunks {
        let base = i * 4;
        s0 += a[base] * b[base];
        s1 += a[base + 1] * b[base + 1];
        s2 += a[base + 2] * b[base + 2];
        s3 += a[base + 3] * b[base + 3];
    }
    let mut tail = 0.0_f64;
    for i in (chunks * 4)..n {
        tail += a[i] * b[i];
    }
    (s0 + s1) + (s2 + s3) + tail
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn reverse_fdn_step_fast(
    f: &UnitaryFdnBank,
    coupled_active: &[Option<usize>],
    ptrs: &mut [usize],
    gp: f64,
    vb_pre_row: &[f64],
    y_raw_row: &[f64],
    wm_row: &[f64],
    adj_p: &mut [f64],
    adj_fdn: &mut [f64],
    d_fdn_phi: &mut [f64],
    d_fdn_gain: &mut [f64],
    d_fdn_rad: &mut [f64],
) {
    let fc = f.channels;
    let f_lossless = f.lossless_audit;
    let mut adj_y_raw = [0.0_f64; MAX_FDN_CHANNELS];
    let mut adj_wm = [0.0_f64; MAX_FDN_CHANNELS];
    for ch in 0..fc {
        let fdn_rad_m = 0.5 * (f.rad_l[ch] + f.rad_r[ch]);
        d_fdn_rad[ch] += gp * y_raw_row[ch];
        adj_y_raw[ch] = gp * fdn_rad_m;

        let ptr = ptrs[ch];
        let awin = adj_fdn[f.offsets[ch] + ptr];
        let gain = if f_lossless { 1.0 } else { f.gain[ch] };
        let wm = wm_row[ch];

        if let Some(m_idx) = coupled_active[ch] {
            let vb = vb_pre_row[ch];
            let (cs, sn) = (f.cos_port[ch], f.sin_port[ch]);
            let p_next = cs * vb + sn * wm;
            let w_pre = cs * wm - sn * vb;
            if !f_lossless {
                d_fdn_gain[ch] += awin * w_pre;
            }
            let awpre = awin * gain;
            let ap = adj_p[m_idx];
            d_fdn_phi[ch] += ap * w_pre - awpre * p_next;
            adj_p[m_idx] = ap * cs - awpre * sn;
            adj_wm[ch] = ap * sn + awpre * cs;
        } else {
            if !f_lossless {
                d_fdn_gain[ch] += awin * wm;
            }
            adj_wm[ch] = awin * gain;
        }
    }
    apply_unitary_mixer(f.mixer, &mut adj_wm[..fc]);
    for ch in 0..fc {
        let ptr = ptrs[ch];
        let len = f.lens[ch];
        adj_fdn[f.offsets[ch] + ptr] = adj_y_raw[ch] + adj_wm[ch];
        ptrs[ch] = if ptr == 0 { len - 1 } else { ptr - 1 };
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
        self.run_with_eps(group, index, analytical, self.eps, perturb);
    }

    fn run_with_eps<P: Fn(&mut ModalFdnBpttModel, f64)>(
        &mut self,
        group: &str,
        index: usize,
        analytical: f64,
        step_eps: f64,
        perturb: P,
    ) {
        let mut mp = self.model.clone();
        perturb(&mut mp, 1.0);
        let (lp, _) = (self.loss_and_dy)(&mp.forward_3ch(self.drive_v, self.drive_h, self.drive_l));
        let mut mm = self.model.clone();
        perturb(&mut mm, -1.0);
        let (lm, _) = (self.loss_and_dy)(&mm.forward_3ch(self.drive_v, self.drive_h, self.drive_l));
        let central_fd = (lp - lm) / (2.0 * step_eps);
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

const EPS_RMS: f64 = 1e-12_f64;
const EPS_POW: f64 = 1e-8_f64;

#[derive(Clone, Debug)]
struct FusedAttackCache {
    k_start: usize,
    k_end: usize,
    frame_weights: Vec<f64>,
    /// Index into `t_log_pow_hf` row (or `u32::MAX` when frame weight is `0.0`).
    frame_row: Vec<u32>,
    t_log_pow_hf: Vec<f64>,
}

#[derive(Clone, Debug)]
struct StftScaleCache {
    sz: usize,
    hop: usize,
    n_frames: usize,
    plan: Radix2Fft,
    win: Vec<f64>,
    k_start: usize,
    k_end: usize,
    bin_weights: Vec<f64>,
    /// Contiguous `[n_frames * (k_end - k_start)]` precomputed `(pt + EPS_POW).ln()`.
    t_log_pow: Vec<f64>,
    fused_attack: Option<FusedAttackCache>,
}

#[derive(Clone, Debug)]
struct EnvLossCache {
    win_len: usize,
    hop: usize,
    n_env: usize,
    coeff: f64,
    inv_w: f64,
    t_log_e: Vec<f64>,
}

#[derive(Clone, Debug)]
struct AttackTransientCache {
    sz: usize,
    hop: usize,
    plan: Radix2Fft,
    win: Vec<f64>,
    k_start: usize,
    k_end: usize,
    /// Only frames with strictly positive onset weight `(frame_idx, wf)`.
    active_frames: Vec<(usize, f64)>,
    /// Contiguous `[active_frames.len() * (k_end - k_start)]` precomputed `(pt + EPS_POW).ln()`.
    t_log_pow_hf: Vec<f64>,
}

/// Precomputed target-side MR-STFT plans, periodic Hann windows, target log-power spectra,
/// 10 ms target envelope energies, and causal 60 ms HF attack onset weights for one window.
#[derive(Clone, Debug)]
struct TargetLossCache {
    n: usize,
    max_fft_sz: usize,
    scales: Vec<StftScaleCache>,
    env: Option<EnvLossCache>,
    standalone_attack: Option<AttackTransientCache>,
}

impl TargetLossCache {
    #[allow(clippy::too_many_arguments)]
    fn build(
        target: &[f64],
        target_scale: f64,
        sample_rate_hz: f64,
        fft_sizes: &[usize],
        weight_envelope: f64,
        weight_attack_transient: f64,
        f_min_hz: f64,
    ) -> Self {
        let n = target.len();
        if n == 0 {
            return Self {
                n: 0,
                max_fft_sz: 0,
                scales: Vec::new(),
                env: None,
                standalone_attack: None,
            };
        }

        let t_norm: Vec<f64> = if (target_scale - 1.0).abs() > 0.0 {
            target.iter().map(|&v| v / target_scale).collect()
        } else {
            target.to_vec()
        };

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

        let sr_eff = sample_rate_hz.max(1.0);
        let n_scales = active_sizes.len().max(1) as f64;
        let f_max_perceptual = (0.38 * sr_eff).min(16_000.0);
        let f_min_perceptual = f_min_hz.clamp(20.0, 0.25 * sr_eff);

        let mut max_fft_sz = 0_usize;
        let mut scales = Vec::with_capacity(active_sizes.len());
        let mut attack_fused_into: Option<usize> = None;
        let mut scratch = FftScratch::default();

        for sz in active_sizes {
            max_fft_sz = max_fft_sz.max(sz);
            scratch.ensure_size(sz);
            let hop = (sz / 4).max(1);
            let plan = Radix2Fft::new(sz);
            let (win, _) = periodic_hann(sz);
            let n_bins = sz / 2 + 1;
            let n_frames = (n - sz) / hop + 1;

            // Glasberg & Moore (1990) ERB perceptual density weighting (`dERB/df ~ 1/(f + 228.8 Hz)`)
            // across `[f_min_perceptual, min(0.38*sr, 16 kHz)]`.
            let mut full_weights = vec![0.0_f64; n_bins];
            let mut w_sum = 0.0_f64;
            for (k, w) in full_weights.iter_mut().enumerate() {
                let f_hz = (k as f64) * sr_eff / (sz as f64);
                if f_hz >= f_min_perceptual && f_hz <= f_max_perceptual {
                    let wk = 1.0 / (f_hz + 228.8);
                    *w = wk;
                    w_sum += wk;
                }
            }
            if w_sum > 0.0 {
                let norm = 1.0 / (n_scales * (n_frames as f64) * w_sum);
                for w in &mut full_weights {
                    *w *= norm;
                }
            } else {
                let uniform = 1.0 / (n_scales * (n_frames * n_bins) as f64);
                full_weights.fill(uniform);
            }

            let k_start = full_weights.iter().position(|&w| w > 0.0).unwrap_or(n_bins);
            let k_end = full_weights
                .iter()
                .rposition(|&w| w > 0.0)
                .map_or(k_start, |idx| idx + 1);
            let active_bins = k_end.saturating_sub(k_start);
            let bin_weights = full_weights[k_start..k_end].to_vec();

            let mut t_log_pow = vec![0.0_f64; n_frames * active_bins];
            for f in 0..n_frames {
                let start = f * hop;
                for i in 0..sz {
                    scratch.p_re[i] = t_norm[start + i] * win[i];
                    scratch.p_im[i] = 0.0;
                }
                plan.complex_fft_in_place(&mut scratch.p_re[..sz], &mut scratch.p_im[..sz]);
                let row = &mut t_log_pow[f * active_bins..(f + 1) * active_bins];
                for (j, slot) in row.iter_mut().enumerate() {
                    let k = k_start + j;
                    let pt = scratch.p_re[k] * scratch.p_re[k] + scratch.p_im[k] * scratch.p_im[k];
                    *slot = (pt + EPS_POW).ln();
                }
            }

            if sz == 256 && attack_fused_into.is_none() {
                attack_fused_into = Some(scales.len());
            }
            scales.push(StftScaleCache {
                sz,
                hop,
                n_frames,
                plan,
                win,
                k_start,
                k_end,
                bin_weights,
                t_log_pow,
                fused_attack: None,
            });
        }

        let env = if weight_envelope > 0.0 && n >= 16 {
            let win_len = ((0.010 * sr_eff).round() as usize).clamp(16, n).min(n);
            let hop = (win_len / 2).max(8);
            let n_env = (n - win_len) / hop + 1;
            let coeff = weight_envelope / n_env as f64;
            let inv_w = 1.0 / win_len as f64;
            let mut t_log_e = Vec::with_capacity(n_env);
            for f in 0..n_env {
                let start = f * hop;
                let et = t_norm[start..start + win_len]
                    .iter()
                    .map(|&v| v * v)
                    .sum::<f64>()
                    * inv_w;
                t_log_e.push((et + EPS_POW).ln());
            }
            Some(EnvLossCache {
                win_len,
                hop,
                n_env,
                coeff,
                inv_w,
                t_log_e,
            })
        } else {
            None
        };

        // Precompute target-onset-weighted short-window (0..60 ms) HF transient cache.
        // Fuse directly into the `sz == 256` scale when present to avoid duplicate FFTs.
        let mut standalone_attack = None;
        if weight_attack_transient > 0.0 && n >= 256 {
            let sz = 256_usize;
            let hop = 64_usize;
            let n_bins = sz / 2 + 1;
            let n_frames = (n - sz) / hop + 1;
            let f_lo = 500.0_f64.max(f_min_hz);
            let f_hi = (0.38 * sr_eff).min(14_000.0);

            let mut k_start = n_bins;
            let mut k_end = 0_usize;
            for k in 0..n_bins {
                let f_hz = (k as f64) * sr_eff / (sz as f64);
                if f_hz >= f_lo && f_hz <= f_hi {
                    k_start = k_start.min(k);
                    k_end = k + 1;
                }
            }
            let n_hf = k_end.saturating_sub(k_start);
            if n_hf > 0 && n_frames >= 2 {
                let (plan, win) = if let Some(idx) = attack_fused_into {
                    (scales[idx].plan.clone(), scales[idx].win.clone())
                } else {
                    (Radix2Fft::new(sz), periodic_hann(sz).0)
                };
                scratch.ensure_size(sz);
                let mut t_pow_hf_all = vec![0.0_f64; n_frames * n_hf];
                let mut frame_log_e = vec![0.0_f64; n_frames];
                for (f, log_e_slot) in frame_log_e.iter_mut().enumerate() {
                    let start = f * hop;
                    for i in 0..sz {
                        scratch.p_re[i] = t_norm[start + i] * win[i];
                        scratch.p_im[i] = 0.0;
                    }
                    plan.complex_fft_in_place(&mut scratch.p_re[..sz], &mut scratch.p_im[..sz]);
                    let mut e_hf = 0.0_f64;
                    let row = &mut t_pow_hf_all[f * n_hf..(f + 1) * n_hf];
                    for (j, slot) in row.iter_mut().enumerate() {
                        let k = k_start + j;
                        let pt =
                            scratch.p_re[k] * scratch.p_re[k] + scratch.p_im[k] * scratch.p_im[k];
                        *slot = pt;
                        e_hf += pt;
                    }
                    *log_e_slot = (e_hf + EPS_POW).ln();
                }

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
                    let inv_scale = weight_attack_transient / (w_sum * n_hf as f64);
                    if let Some(idx) = attack_fused_into {
                        let mut frame_weights = Vec::with_capacity(n_frames);
                        let mut frame_row = Vec::with_capacity(n_frames);
                        let mut t_log_pow_hf = Vec::new();
                        let mut row_idx = 0_u32;
                        for (f, &w_raw) in w_att.iter().enumerate() {
                            let wf = w_raw * inv_scale;
                            frame_weights.push(wf);
                            if wf > 0.0 {
                                frame_row.push(row_idx);
                                row_idx += 1;
                                for &pt in &t_pow_hf_all[f * n_hf..(f + 1) * n_hf] {
                                    t_log_pow_hf.push((pt + EPS_POW).ln());
                                }
                            } else {
                                frame_row.push(u32::MAX);
                            }
                        }
                        scales[idx].fused_attack = Some(FusedAttackCache {
                            k_start,
                            k_end,
                            frame_weights,
                            frame_row,
                            t_log_pow_hf,
                        });
                    } else {
                        max_fft_sz = max_fft_sz.max(sz);
                        let mut active_frames = Vec::new();
                        let mut t_log_pow_hf = Vec::new();
                        for (f, &w_raw) in w_att.iter().enumerate() {
                            let wf = w_raw * inv_scale;
                            if wf > 0.0 {
                                active_frames.push((f, wf));
                                for &pt in &t_pow_hf_all[f * n_hf..(f + 1) * n_hf] {
                                    t_log_pow_hf.push((pt + EPS_POW).ln());
                                }
                            }
                        }
                        standalone_attack = Some(AttackTransientCache {
                            sz,
                            hop,
                            plan,
                            win,
                            k_start,
                            k_end,
                            active_frames,
                            t_log_pow_hf,
                        });
                    }
                }
            }
        }

        Self {
            n,
            max_fft_sz,
            scales,
            env,
            standalone_attack,
        }
    }

    /// Evaluates loss and `dL / d(p_norm)` writing into `grad_norm[..n]` with zero allocations.
    /// Returns `(loss, dot(grad_norm, p_norm))`.
    fn eval_p_norm(
        &self,
        p_norm: &[f64],
        grad_norm: &mut [f64],
        scratch: &mut FftScratch,
        need_grad: bool,
    ) -> (f64, f64) {
        let n = self.n.min(p_norm.len());
        if n == 0 {
            return (0.0, 0.0);
        }
        scratch.ensure_size(self.max_fft_sz);
        if need_grad {
            grad_norm[..n].fill(0.0);
        }

        let mut loss = 0.0_f64;
        for sc in &self.scales {
            let sz = sc.sz;
            let half_sz = sz / 2;
            let hop = sc.hop;
            let win = &sc.win[..sz];
            let k_start = sc.k_start;
            let k_end = sc.k_end;
            let active_bins = k_end.saturating_sub(k_start);
            let bin_weights = &sc.bin_weights;
            let p_re = &mut scratch.p_re[..sz];
            let p_im = &mut scratch.p_im[..sz];
            let g_re = &mut scratch.g_re[..sz];
            let g_im = &mut scratch.g_im[..sz];

            for f in 0..sc.n_frames {
                let start = f * hop;
                for i in 0..sz {
                    p_re[i] = p_norm[start + i] * win[i];
                    p_im[i] = 0.0;
                }
                sc.plan.complex_fft_in_place(p_re, p_im);

                if need_grad {
                    g_re.fill(0.0);
                    g_im.fill(0.0);
                }
                let t_row = &sc.t_log_pow[f * active_bins..(f + 1) * active_bins];
                for j in 0..active_bins {
                    let k = k_start + j;
                    let coeff = bin_weights[j];
                    let pr = p_re[k];
                    let pi = p_im[k];
                    let pp = pr * pr + pi * pi;
                    let diff = (pp + EPS_POW).ln() - t_row[j];
                    loss += 0.5 * coeff * diff * diff;
                    if need_grad {
                        let d_pp = coeff * diff / (pp + EPS_POW);
                        let gr = 2.0 * d_pp * pr;
                        let gi = 2.0 * d_pp * pi;
                        if k == 0 || k == half_sz {
                            g_re[k] += gr;
                        } else {
                            g_re[k] += 0.5 * gr;
                            g_im[k] -= 0.5 * gi;
                            g_re[sz - k] += 0.5 * gr;
                            g_im[sz - k] += 0.5 * gi;
                        }
                    }
                }

                if let Some(ref att) = sc.fused_attack {
                    let wf = att.frame_weights[f];
                    if wf > 0.0 {
                        let n_hf = att.k_end - att.k_start;
                        let row_idx = att.frame_row[f] as usize;
                        let t_att = &att.t_log_pow_hf[row_idx * n_hf..(row_idx + 1) * n_hf];
                        for (j, &t_log_pt) in t_att.iter().enumerate() {
                            let k = att.k_start + j;
                            let pr = p_re[k];
                            let pi = p_im[k];
                            let pp = pr * pr + pi * pi;
                            let diff = (pp + EPS_POW).ln() - t_log_pt;
                            loss += 0.5 * wf * diff * diff;
                            if need_grad {
                                let d_pp = wf * diff / (pp + EPS_POW);
                                let gr = 2.0 * d_pp * pr;
                                let gi = 2.0 * d_pp * pi;
                                if k == 0 || k == half_sz {
                                    g_re[k] += gr;
                                } else {
                                    g_re[k] += 0.5 * gr;
                                    g_im[k] -= 0.5 * gi;
                                    g_re[sz - k] += 0.5 * gr;
                                    g_im[sz - k] += 0.5 * gi;
                                }
                            }
                        }
                    }
                }

                if need_grad {
                    // Conjugate-symmetric forward FFT yields exact dL / d(windowed_frame) in g_re.
                    sc.plan.complex_fft_in_place(g_re, g_im);
                    let dst = &mut grad_norm[start..start + sz];
                    for i in 0..sz {
                        dst[i] += win[i] * g_re[i];
                    }
                }
            }
        }

        if let Some(ref env) = self.env {
            let win_len = env.win_len;
            let hop = env.hop;
            let coeff = env.coeff;
            let inv_w = env.inv_w;
            for (f, &t_log_e) in env.t_log_e.iter().enumerate().take(env.n_env) {
                let start = f * hop;
                let frame = &p_norm[start..start + win_len];
                let ep = frame.iter().map(|&v| v * v).sum::<f64>() * inv_w;
                let diff = (ep + EPS_POW).ln() - t_log_e;
                loss += 0.5 * coeff * diff * diff;
                if need_grad {
                    let scale = coeff * diff / (ep + EPS_POW) * (2.0 * inv_w);
                    let dst = &mut grad_norm[start..start + win_len];
                    for i in 0..win_len {
                        dst[i] += scale * frame[i];
                    }
                }
            }
        }

        if let Some(ref att) = self.standalone_attack {
            let sz = att.sz;
            let half_sz = sz / 2;
            let hop = att.hop;
            let win = &att.win[..sz];
            let n_hf = att.k_end - att.k_start;
            let p_re = &mut scratch.p_re[..sz];
            let p_im = &mut scratch.p_im[..sz];
            let g_re = &mut scratch.g_re[..sz];
            let g_im = &mut scratch.g_im[..sz];
            for (row_idx, &(f, wf)) in att.active_frames.iter().enumerate() {
                let start = f * hop;
                for i in 0..sz {
                    p_re[i] = p_norm[start + i] * win[i];
                    p_im[i] = 0.0;
                }
                att.plan.complex_fft_in_place(p_re, p_im);
                if need_grad {
                    g_re.fill(0.0);
                    g_im.fill(0.0);
                }
                let t_att = &att.t_log_pow_hf[row_idx * n_hf..(row_idx + 1) * n_hf];
                for (j, &t_log_pt) in t_att.iter().enumerate() {
                    let k = att.k_start + j;
                    let pr = p_re[k];
                    let pi = p_im[k];
                    let pp = pr * pr + pi * pi;
                    let diff = (pp + EPS_POW).ln() - t_log_pt;
                    loss += 0.5 * wf * diff * diff;
                    if need_grad {
                        let d_pp = wf * diff / (pp + EPS_POW);
                        let gr = 2.0 * d_pp * pr;
                        let gi = 2.0 * d_pp * pi;
                        if k == 0 || k == half_sz {
                            g_re[k] += gr;
                        } else {
                            g_re[k] += 0.5 * gr;
                            g_im[k] -= 0.5 * gi;
                            g_re[sz - k] += 0.5 * gr;
                            g_im[sz - k] += 0.5 * gi;
                        }
                    }
                }
                if need_grad {
                    att.plan.complex_fft_in_place(g_re, g_im);
                    let dst = &mut grad_norm[start..start + sz];
                    for i in 0..sz {
                        dst[i] += win[i] * g_re[i];
                    }
                }
            }
        }

        let dot = if need_grad {
            grad_norm[..n]
                .iter()
                .zip(&p_norm[..n])
                .map(|(&g, &y)| g * y)
                .sum::<f64>()
        } else {
            0.0
        };
        (loss, dot)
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
    let (p_norm, p_scale) = if normalize_rms {
        let ms = pred[..n].iter().map(|&v| v * v).sum::<f64>() / n as f64;
        let s = (ms + EPS_RMS).sqrt();
        (pred[..n].iter().map(|&v| v / s).collect::<Vec<f64>>(), s)
    } else {
        (pred[..n].to_vec(), 1.0)
    };
    let t_scale = if normalize_rms {
        let ms = target[..n].iter().map(|&v| v * v).sum::<f64>() / n as f64;
        (ms + EPS_RMS).sqrt()
    } else {
        1.0
    };
    let cache = TargetLossCache::build(
        &target[..n],
        t_scale,
        sample_rate_hz,
        fft_sizes,
        weight_envelope,
        weight_attack_transient,
        f_min_hz,
    );
    let mut grad_norm = vec![0.0_f64; n];
    let mut scratch = FftScratch::default();
    let (loss, dot) = cache.eval_p_norm(&p_norm, &mut grad_norm, &mut scratch, true);
    if normalize_rms {
        let dot_mean = dot / n as f64;
        let inv_s = 1.0 / p_scale;
        for (g, &y) in grad_norm.iter_mut().zip(&p_norm) {
            *g = (*g - y * dot_mean) * inv_s;
        }
    }
    (loss, grad_norm)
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
    /// Number of worker threads for multi-window BPTT (`1..=3`, default `1`).
    #[serde(default = "default_bptt_threads")]
    pub threads: usize,
}

const fn default_bptt_weight_attack_transient() -> f64 {
    0.35
}

const fn default_bptt_threads() -> usize {
    1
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
            threads: default_bptt_threads(),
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

fn validate_stage2_windows(
    windows: &[Stage2BpttWindow<'_>],
    sample_rate_hz: f64,
) -> Result<f64, &'static str> {
    if !sample_rate_hz.is_finite() || sample_rate_hz < 48_000.0 {
        return Err("Stage2BodyBpttCalibrator sample rate must be finite and at least 48000 Hz");
    }
    if windows.is_empty() {
        return Err("Stage2BodyBpttCalibrator requires at least one training window");
    }
    let mut total_samples = 0_usize;
    for win in windows {
        let n = win.drive_v.len();
        if n == 0
            || win.drive_h.len() != n
            || win.target.len() != n
            || (!win.drive_l.is_empty() && win.drive_l.len() != n)
            || (!win.aux_rad.is_empty() && win.aux_rad.len() != n)
        {
            return Err("BPTT window buffers must be nonempty and have matching lengths");
        }
        total_samples = total_samples.saturating_add(n);
    }
    let duration_s = total_samples as f64 / sample_rate_hz;
    if !duration_s.is_finite()
        || duration_s <= 0.0
        || duration_s > super::MAX_CALIBRATION_AUDIO_SECONDS
    {
        return Err("aggregate calibration window duration must be in (0, 60] seconds");
    }
    Ok(duration_s)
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

struct WindowSlot<'a> {
    win: Stage2BpttWindow<'a>,
    model: ModalFdnBpttModel,
    ws: BpttWorkspace,
    loss_scratch: LossScratch,
    cache: TargetLossCache,
    flat_g: Vec<f64>,
    win_n: usize,
    frames: usize,
    p_sq_sum: f64,
    p_scale: f64,
    spec_loss: f64,
    dot_sum: f64,
}

impl Stage2BodyBpttCalibrator {
    /// Constructs a Stage-2 BPTT calibrator from a differentiable body model and its SI baseline.
    pub fn new(
        model: ModalFdnBpttModel,
        baseline: PassiveBodyBaseline,
        config: Stage2BpttConfig,
    ) -> Result<Self, &'static str> {
        if !model.sample_rate_hz.is_finite() || model.sample_rate_hz < 48_000.0 {
            return Err(
                "Stage2BodyBpttCalibrator sample rate must be finite and at least 48000 Hz",
            );
        }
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

    fn build_window_slots<'a>(
        &self,
        f_min_loss: f64,
        param_len: usize,
        windows: &[Stage2BpttWindow<'a>],
    ) -> Vec<WindowSlot<'a>> {
        let sr = self.model.sample_rate_hz;
        let fft_sizes = &self.config.fft_sizes;
        let w_env = self.config.weight_envelope;
        let w_att = self.config.weight_attack_transient;
        let norm_rms = self.config.normalize_rms;
        let use_shared_rms = norm_rms && windows.len() > 1;

        let shared_t_scale = if use_shared_rms {
            let mut t_sq_sum = 0.0_f64;
            let mut total_n = 0_usize;
            for win in windows {
                let n = win
                    .drive_v
                    .len()
                    .min(win.drive_h.len())
                    .min(win.target.len());
                t_sq_sum += win.target[..n].iter().map(|&v| v * v).sum::<f64>();
                total_n += n;
            }
            (t_sq_sum / total_n.max(1) as f64 + EPS_RMS).sqrt()
        } else {
            1.0
        };

        let mut slots = Vec::with_capacity(windows.len());
        for &win in windows {
            let win_n = win
                .drive_v
                .len()
                .min(win.drive_h.len())
                .min(win.target.len());
            let t_scale = if use_shared_rms {
                shared_t_scale
            } else if norm_rms && win_n > 0 {
                let ms = win.target[..win_n].iter().map(|&v| v * v).sum::<f64>() / win_n as f64;
                (ms + EPS_RMS).sqrt()
            } else {
                1.0
            };
            let cache = TargetLossCache::build(
                &win.target[..win_n],
                t_scale,
                sr,
                fft_sizes,
                w_env,
                w_att,
                f_min_loss,
            );
            slots.push(WindowSlot {
                win,
                model: self.model.clone(),
                ws: BpttWorkspace::new(),
                loss_scratch: LossScratch::default(),
                cache,
                flat_g: vec![0.0_f64; param_len],
                win_n,
                frames: 0,
                p_sq_sum: 0.0,
                p_scale: 1.0,
                spec_loss: 0.0,
                dot_sum: 0.0,
            });
        }
        slots
    }

    fn pullback_slot_gradients(
        preset: &PassiveBodyBpttPreset,
        baseline: &PassiveBodyBaseline,
        base_bw_l: Option<&[f64]>,
        raw_g: &BpttGradients,
        loss_scratch: &mut LossScratch,
        flat_g_out: &mut [f64],
    ) {
        let (dv_ref, dh_ref): (&[f64], &[f64]) = if let Some(bl) = base_bw_l {
            let nm = baseline.n_modes().min(bl.len()).min(raw_g.d_bw_l.len());
            loss_scratch.d_bw_v_eff.resize(raw_g.d_bw_v.len(), 0.0);
            loss_scratch.d_bw_v_eff.copy_from_slice(&raw_g.d_bw_v);
            loss_scratch.d_bw_h_eff.resize(raw_g.d_bw_h.len(), 0.0);
            loss_scratch.d_bw_h_eff.copy_from_slice(&raw_g.d_bw_h);
            for m in 0..nm {
                let contrib = raw_g.d_bw_l[m] * bl[m];
                if contrib == 0.0 {
                    continue;
                }
                if baseline.bw_v[m].abs() > 1e-12 {
                    loss_scratch.d_bw_v_eff[m] += contrib / baseline.bw_v[m];
                } else if baseline.bw_h[m].abs() > 1e-12 {
                    loss_scratch.d_bw_h_eff[m] += contrib / baseline.bw_h[m];
                }
            }
            (&loss_scratch.d_bw_v_eff, &loss_scratch.d_bw_h_eff)
        } else {
            (&raw_g.d_bw_v, &raw_g.d_bw_h)
        };
        let p_grad = preset.pullback_gradients(
            baseline,
            &raw_g.d_sigma,
            dv_ref,
            dh_ref,
            &raw_g.d_modal_rad,
            &raw_g.d_fdn_phi,
            &raw_g.d_fdn_gain,
            &raw_g.d_fdn_rad,
        );
        let win_flat = p_grad.to_flat_vec();
        flat_g_out.copy_from_slice(&win_flat);
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_slots_cached(
        &self,
        preset: &PassiveBodyBpttPreset,
        ops: &PassiveBodyOperators,
        flat: &[f64],
        slots: &mut [WindowSlot<'_>],
        flat_g: &mut [f64],
        need_grad: bool,
    ) -> Result<f64, &'static str> {
        let n_win = slots.len();
        let inv_w = 1.0 / n_win as f64;
        let norm_rms = self.config.normalize_rms;
        let use_shared_rms = norm_rms && n_win > 1;
        let n_threads = self.config.threads.clamp(1, 3).min(n_win);
        let chunk_size = n_win.div_ceil(n_threads);
        let baseline = &self.baseline;
        let base_bw_l = self.base_bw_l.as_deref();

        // Phase 1: Single forward pass per window recording post-step state in persistent workspace.
        let run_phase1 = |chunk: &mut [WindowSlot<'_>]| -> Result<(), &'static str> {
            for slot in chunk {
                slot.model
                    .apply_projected_ops_with_long(ops, baseline, base_bw_l)?;
                let frames = slot.model.forward_record(
                    slot.win.drive_v,
                    slot.win.drive_h,
                    slot.win.drive_l,
                    slot.win.aux_rad,
                    &mut slot.ws,
                );
                slot.frames = frames;
                let n = slot.win_n.min(frames);
                slot.p_sq_sum = if norm_rms {
                    slot.ws.out[..n].iter().map(|&v| v * v).sum::<f64>()
                } else {
                    0.0
                };
            }
            Ok(())
        };
        if n_threads > 1 {
            std::thread::scope(|scope| {
                let handles: Vec<_> = slots
                    .chunks_mut(chunk_size)
                    .map(|chunk| scope.spawn(move || run_phase1(chunk)))
                    .collect();
                for h in handles {
                    h.join()
                        .map_err(|_| "BPTT worker panicked in forward pass")??;
                }
                Ok::<(), &'static str>(())
            })?;
        } else {
            run_phase1(slots)?;
        }

        let mut total_n = 0_usize;
        let mut p_sq_total = 0.0_f64;
        if use_shared_rms {
            for slot in slots.iter() {
                total_n += slot.win_n.min(slot.frames);
                p_sq_total += slot.p_sq_sum;
            }
        }
        let shared_p_scale = if use_shared_rms {
            (p_sq_total / total_n.max(1) as f64 + EPS_RMS).sqrt()
        } else {
            1.0
        };

        // Phase 2: Cached target MR-STFT + envelope + attack loss; also runs reverse pass immediately
        // when not using shared multi-window RMS so only 1 parallel barrier is needed in that case.
        let run_phase2 = |chunk: &mut [WindowSlot<'_>]| {
            for slot in chunk {
                let n = slot.win_n.min(slot.frames);
                let p_scale = if use_shared_rms {
                    shared_p_scale
                } else if norm_rms && n > 0 {
                    (slot.p_sq_sum / n as f64 + EPS_RMS).sqrt()
                } else {
                    1.0
                };
                slot.p_scale = p_scale;
                slot.loss_scratch.p_norm.resize(n, 0.0);
                if norm_rms {
                    for (dst, &v) in slot.loss_scratch.p_norm[..n]
                        .iter_mut()
                        .zip(&slot.ws.out[..n])
                    {
                        *dst = v / p_scale;
                    }
                } else {
                    slot.loss_scratch.p_norm[..n].copy_from_slice(&slot.ws.out[..n]);
                }
                slot.loss_scratch.grad_norm.resize(n, 0.0);
                let (w_loss, w_dot) = slot.cache.eval_p_norm(
                    &slot.loss_scratch.p_norm[..n],
                    &mut slot.loss_scratch.grad_norm[..n],
                    &mut slot.loss_scratch.fft_scratch,
                    need_grad,
                );
                slot.spec_loss = w_loss;
                slot.dot_sum = w_dot;
                if need_grad && !use_shared_rms {
                    if norm_rms && n > 0 {
                        let dot_mean = w_dot / n as f64;
                        let inv_s = 1.0 / p_scale;
                        for (g, &y) in slot.loss_scratch.grad_norm[..n]
                            .iter_mut()
                            .zip(&slot.loss_scratch.p_norm[..n])
                        {
                            *g = (*g - y * dot_mean) * inv_s;
                        }
                    }
                    slot.model.reverse_from_recorded(
                        slot.frames,
                        slot.win.drive_v,
                        slot.win.drive_h,
                        slot.win.drive_l,
                        &slot.loss_scratch.grad_norm[..n],
                        &mut slot.ws,
                    );
                    Self::pullback_slot_gradients(
                        preset,
                        baseline,
                        base_bw_l,
                        &slot.ws.grads,
                        &mut slot.loss_scratch,
                        &mut slot.flat_g,
                    );
                }
            }
        };
        if n_threads > 1 {
            std::thread::scope(|scope| {
                let handles: Vec<_> = slots
                    .chunks_mut(chunk_size)
                    .map(|chunk| scope.spawn(move || run_phase2(chunk)))
                    .collect();
                for h in handles {
                    h.join()
                        .map_err(|_| "BPTT worker panicked in STFT loss pass")?;
                }
                Ok::<(), &'static str>(())
            })?;
        } else {
            run_phase2(slots);
        }

        // Deterministic reduction in window index order 0..n_win.
        let mut spec_loss = 0.0_f64;
        let mut shared_dot_sum = 0.0_f64;
        for slot in slots.iter() {
            spec_loss += inv_w * slot.spec_loss;
            if use_shared_rms {
                shared_dot_sum += inv_w * slot.dot_sum;
            }
        }

        // Phase 3: Shared-RMS exact chain-rule dl_dy + reverse BPTT from recorded forward state.
        if need_grad && use_shared_rms {
            let shared_dot_mean = shared_dot_sum / total_n.max(1) as f64;
            let inv_s = 1.0 / shared_p_scale;
            let run_phase3 = |chunk: &mut [WindowSlot<'_>]| {
                for slot in chunk {
                    let n = slot.win_n.min(slot.frames);
                    slot.loss_scratch.dl_dy.resize(n, 0.0);
                    for ((dst, &gn), &yn) in slot.loss_scratch.dl_dy[..n]
                        .iter_mut()
                        .zip(&slot.loss_scratch.grad_norm[..n])
                        .zip(&slot.loss_scratch.p_norm[..n])
                    {
                        *dst = (inv_w * gn - yn * shared_dot_mean) * inv_s;
                    }
                    slot.model.reverse_from_recorded(
                        slot.frames,
                        slot.win.drive_v,
                        slot.win.drive_h,
                        slot.win.drive_l,
                        &slot.loss_scratch.dl_dy[..n],
                        &mut slot.ws,
                    );
                    Self::pullback_slot_gradients(
                        preset,
                        baseline,
                        base_bw_l,
                        &slot.ws.grads,
                        &mut slot.loss_scratch,
                        &mut slot.flat_g,
                    );
                }
            };
            if n_threads > 1 {
                std::thread::scope(|scope| {
                    let handles: Vec<_> = slots
                        .chunks_mut(chunk_size)
                        .map(|chunk| scope.spawn(move || run_phase3(chunk)))
                        .collect();
                    for h in handles {
                        h.join()
                            .map_err(|_| "BPTT worker panicked in reverse pass")?;
                    }
                    Ok::<(), &'static str>(())
                })?;
            } else {
                run_phase3(slots);
            }
        }

        let mut reg_loss = 0.0_f64;
        if need_grad {
            flat_g.fill(0.0);
            let g_scale = if use_shared_rms { 1.0 } else { inv_w };
            for slot in slots.iter() {
                for (dst, &g) in flat_g.iter_mut().zip(&slot.flat_g) {
                    *dst += g_scale * g;
                }
            }
        }
        if self.config.l2_reg > 0.0 {
            let l2 = self.config.l2_reg;
            if need_grad {
                for (g, &x) in flat_g.iter_mut().zip(flat) {
                    reg_loss += 0.5 * l2 * x * x;
                    *g += l2 * x;
                }
            } else {
                for &x in flat {
                    reg_loss += 0.5 * l2 * x * x;
                }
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
                        if need_grad {
                            flat_g[base + i] -= sm * d;
                            flat_g[base + i + 1] += sm * d;
                        }
                    }
                }
            }
        }
        Ok(spec_loss + reg_loss)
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
        validate_stage2_windows(windows, self.model.sample_rate_hz)?;
        preset.validate()?;
        let ops = preset.project(&self.baseline);
        let flat = preset.to_flat_vec();
        let f_min_loss = preset.bounds.f_min_hz.clamp(40.0, 400.0);
        let mut slots = self.build_window_slots(f_min_loss, flat.len(), windows);
        let mut flat_g = vec![0.0_f64; flat.len()];
        let total_loss =
            self.eval_slots_cached(preset, &ops, &flat, &mut slots, &mut flat_g, true)?;
        // Keep self.model synchronized to the evaluated preset as before.
        self.model.apply_projected_ops_with_long(
            &ops,
            &self.baseline,
            self.base_bw_l.as_deref(),
        )?;
        Ok((total_loss, flat_g))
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

        let g_inf = an_flat.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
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
        validate_stage2_windows(windows, self.model.sample_rate_hz).map_err(str::to_string)?;
        init_preset.validate().map_err(str::to_string)?;
        let t0 = Instant::now();
        let mut cur = init_preset.clone();
        let mut flat = cur.to_flat_vec();
        let mut grad = vec![0.0_f64; flat.len()];
        let mut adam = AdamOptimizer::new(flat.len(), self.config.beta1, self.config.beta2);
        let bound = self.config.latent_bound.abs().max(0.5);
        let f_min_loss = cur.bounds.f_min_hz.clamp(40.0, 400.0);
        let mut slots = self.build_window_slots(f_min_loss, flat.len(), windows);

        let mut best_preset = cur.clone();
        let mut best_loss = f64::INFINITY;
        let mut initial_loss = f64::INFINITY;
        let mut loss_history = Vec::with_capacity(self.config.steps + 1);

        for step in 0..=self.config.steps {
            let need_grad = step < self.config.steps;
            let ops = cur.project(&self.baseline);
            let loss = self
                .eval_slots_cached(&cur, &ops, &flat, &mut slots, &mut grad, need_grad)
                .map_err(str::to_string)?;
            if step == 0 {
                initial_loss = loss;
            }
            if loss.is_finite() && loss < best_loss {
                best_loss = loss;
                best_preset = cur.clone();
            }
            loss_history.push(loss);
            if need_grad {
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

#[cfg(test)]
mod tests {
    use super::*;
    use amphion_core::instruments::PassiveBodyBpttBounds;

    #[allow(clippy::too_many_arguments)]
    fn ref_loss_and_grad(
        cal: &mut Stage2BodyBpttCalibrator,
        preset: &PassiveBodyBpttPreset,
        windows: &[Stage2BpttWindow<'_>],
    ) -> (f64, Vec<f64>) {
        cal.model
            .apply_bptt_preset_with_long(preset, &cal.baseline, cal.base_bw_l.as_deref())
            .unwrap();
        let sr = cal.model.sample_rate_hz;
        let fft_sizes = &cal.config.fft_sizes;
        let w_env = cal.config.weight_envelope;
        let w_att = cal.config.weight_attack_transient;
        let norm_rms = cal.config.normalize_rms;
        let f_min_loss = preset.bounds.f_min_hz.clamp(40.0, 400.0);
        let flat = preset.to_flat_vec();
        let mut flat_g = vec![0.0_f64; flat.len()];
        let mut spec_loss = 0.0_f64;
        let inv_w = 1.0 / windows.len() as f64;
        let use_shared_rms = norm_rms && windows.len() > 1;

        let ref_mr_stft = |pred: &[f64], target: &[f64], norm: bool| -> (f64, Vec<f64>) {
            let n = pred.len().min(target.len());
            if n == 0 {
                return (0.0, Vec::new());
            }
            let (p_norm, p_scale) = if norm {
                let ms = pred[..n].iter().map(|&v| v * v).sum::<f64>() / n as f64;
                let s = (ms + EPS_RMS).sqrt();
                (pred[..n].iter().map(|&v| v / s).collect::<Vec<f64>>(), s)
            } else {
                (pred[..n].to_vec(), 1.0)
            };
            let t_norm: Vec<f64> = if norm {
                let ms = target[..n].iter().map(|&v| v * v).sum::<f64>() / n as f64;
                let s = (ms + EPS_RMS).sqrt();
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
                let sr_eff = sr.max(1.0);
                let f_max_p = (0.38 * sr_eff).min(16_000.0);
                let f_min_p = f_min_loss.clamp(20.0, 0.25 * sr_eff);
                let mut bw = vec![0.0_f64; n_bins];
                let mut w_sum = 0.0_f64;
                for (k, w) in bw.iter_mut().enumerate() {
                    let f_hz = (k as f64) * sr_eff / (sz as f64);
                    if f_hz >= f_min_p && f_hz <= f_max_p {
                        let wk = 1.0 / (f_hz + 228.8);
                        *w = wk;
                        w_sum += wk;
                    }
                }
                if w_sum > 0.0 {
                    let norm_f = 1.0 / (n_scales * (n_frames as f64) * w_sum);
                    for w in &mut bw {
                        *w *= norm_f;
                    }
                } else {
                    bw.fill(1.0 / (n_scales * (n_frames * n_bins) as f64));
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
                        p_re[i] = p_norm[start + i] * win[i];
                        p_im[i] = 0.0;
                        t_re[i] = t_norm[start + i] * win[i];
                        t_im[i] = 0.0;
                    }
                    plan.complex_fft_in_place(&mut p_re, &mut p_im);
                    plan.complex_fft_in_place(&mut t_re, &mut t_im);
                    g_re.fill(0.0);
                    g_im.fill(0.0);
                    for (k, &coeff) in bw.iter().enumerate() {
                        if coeff <= 0.0 {
                            continue;
                        }
                        let pp = p_re[k] * p_re[k] + p_im[k] * p_im[k];
                        let pt = t_re[k] * t_re[k] + t_im[k] * t_im[k];
                        let diff = (pp + EPS_POW).ln() - (pt + EPS_POW).ln();
                        loss += 0.5 * coeff * diff * diff;
                        let d_pp = coeff * diff / (pp + EPS_POW);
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
            if w_env > 0.0 && n >= 16 {
                let win_len = ((0.010 * sr.max(1.0)).round() as usize).clamp(16, n).min(n);
                let hop = (win_len / 2).max(8);
                let n_env = (n - win_len) / hop + 1;
                let coeff = w_env / n_env as f64;
                let inv_w_len = 1.0 / win_len as f64;
                for f in 0..n_env {
                    let start = f * hop;
                    let ep = p_norm[start..start + win_len]
                        .iter()
                        .map(|&v| v * v)
                        .sum::<f64>()
                        * inv_w_len;
                    let et = t_norm[start..start + win_len]
                        .iter()
                        .map(|&v| v * v)
                        .sum::<f64>()
                        * inv_w_len;
                    let diff = (ep + EPS_POW).ln() - (et + EPS_POW).ln();
                    loss += 0.5 * coeff * diff * diff;
                    let scale = coeff * diff / (ep + EPS_POW) * (2.0 * inv_w_len);
                    for i in 0..win_len {
                        grad_norm[start + i] += scale * p_norm[start + i];
                    }
                }
            }
            if w_att > 0.0 && n >= 256 {
                let sz = 256_usize;
                let hop = 64_usize;
                let plan = Radix2Fft::new(sz);
                let (win, _) = periodic_hann(sz);
                let n_bins = sz / 2 + 1;
                let n_frames = (n - sz) / hop + 1;
                let sr_eff = sr.max(1.0);
                let f_lo = 500.0_f64.max(f_min_loss);
                let f_hi = (0.38 * sr_eff).min(14_000.0);
                let hf_bins: Vec<usize> = (0..n_bins)
                    .filter(|&k| {
                        let f_hz = (k as f64) * sr_eff / (sz as f64);
                        f_hz >= f_lo && f_hz <= f_hi
                    })
                    .collect();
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
                            t_pow_all[row_off + k] = t_re[k] * t_re[k] + t_im[k] * t_im[k];
                        }
                        for &k in &hf_bins {
                            e_hf += t_pow_all[row_off + k];
                        }
                        *log_e_slot = (e_hf + EPS_POW).ln();
                    }
                    let hop_s = hop as f64 / sr_eff;
                    let decay_frames = ((0.060 / hop_s).round() as usize).clamp(4, 96);
                    let tau_frames = (0.025 / hop_s).max(1.0);
                    let mut onset_imp = vec![0.0_f64; n_frames];
                    onset_imp[0] = (frame_log_e[0] - (-12.0)).max(0.0);
                    for f in 1..n_frames {
                        onset_imp[f] = (frame_log_e[f] - frame_log_e[f - 1]).max(0.0);
                    }
                    let mut w_att_v = vec![0.0_f64; n_frames];
                    for (f, &imp) in onset_imp.iter().enumerate() {
                        if imp <= 0.0 {
                            continue;
                        }
                        let end_d = (f + decay_frames).min(n_frames);
                        for (df, slot) in w_att_v[f..end_d].iter_mut().enumerate() {
                            *slot += imp * (-(df as f64) / tau_frames).exp();
                        }
                    }
                    let w_sum: f64 = w_att_v.iter().sum();
                    if w_sum > 1e-9 {
                        let inv_scale = w_att / (w_sum * hf_bins.len() as f64);
                        let mut p_re = vec![0.0_f64; sz];
                        let mut p_im = vec![0.0_f64; sz];
                        let mut g_re = vec![0.0_f64; sz];
                        let mut g_im = vec![0.0_f64; sz];
                        for (f, &w_raw) in w_att_v.iter().enumerate() {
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
                                let diff = (pp + EPS_POW).ln() - (pt + EPS_POW).ln();
                                loss += 0.5 * wf * diff * diff;
                                let d_pp = wf * diff / (pp + EPS_POW);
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
            let grad = if norm {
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
        };

        let ref_backward = |mdl: &mut ModalFdnBpttModel,
                            win: Stage2BpttWindow<'_>,
                            dl_dy: &[f64]|
         -> BpttGradients {
            let frames = win.drive_v.len().min(win.drive_h.len());
            let nm = mdl.n_modes;
            let fc = mdl.fdn.as_ref().map_or(0, |f| f.channels);
            mdl.bank.reset();
            if let Some(ref mut f) = mdl.fdn {
                f.reset();
            }
            let mut q_pre = vec![0.0_f64; frames * nm];
            let mut p_pre = vec![0.0_f64; frames * nm];
            let mut p_post = vec![0.0_f64; frames * nm];
            let mut vb_pre = vec![0.0_f64; frames * fc];
            let mut y_raw_hist = vec![0.0_f64; frames * fc];
            let mut wm_hist = vec![0.0_f64; frames * fc];
            for t in 0..frames {
                let mb = t * nm;
                q_pre[mb..mb + nm].copy_from_slice(&mdl.bank.q[..nm]);
                p_pre[mb..mb + nm].copy_from_slice(&mdl.bank.p[..nm]);
                mdl.bank.step_exact_simd(None);
                let fv = win.drive_v[t];
                let fh = win.drive_h[t];
                let fl = win.drive_l.get(t).copied().unwrap_or(0.0);
                for m in 0..nm {
                    if mdl.bank.is_mode_active(m) {
                        mdl.bank.p[m] += fv * mdl.bw_v[m] + fh * mdl.bw_h[m] + fl * mdl.bw_l[m];
                    }
                }
                if let Some(ref mut f) = mdl.fdn {
                    let fb = t * fc;
                    let mut mix_tmp = [0.0_f64; MAX_FDN_CHANNELS];
                    for ch in 0..fc {
                        let raw = f.buf[f.offsets[ch] + f.ptrs[ch]];
                        y_raw_hist[fb + ch] = raw;
                        mix_tmp[ch] = raw;
                        if let Some(&m_idx) = mdl.coupled_modes.get(ch)
                            && m_idx < nm
                            && mdl.bank.is_mode_active(m_idx)
                        {
                            vb_pre[fb + ch] = mdl.bank.p[m_idx];
                        }
                    }
                    apply_unitary_mixer(f.mixer, &mut mix_tmp[..fc]);
                    wm_hist[fb..fb + fc].copy_from_slice(&mix_tmp[..fc]);
                    let _ = f.step_coupled_modal_bank(&mut mdl.bank, &mdl.coupled_modes);
                }
                p_post[mb..mb + nm].copy_from_slice(&mdl.bank.p[..nm]);
            }
            let dt = 1.0 / mdl.sample_rate_hz;
            let mut adj_q = vec![0.0_f64; nm];
            let mut adj_p = vec![0.0_f64; nm];
            let mut adj_fdn = vec![0.0_f64; mdl.fdn.as_ref().map_or(0, |f| f.buf.len())];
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
                    adj_p[m] += gp * mdl.modal_rad[m];
                }
                if let Some(ref f) = mdl.fdn {
                    let fb = t * fc;
                    let mut adj_y_raw = [0.0_f64; MAX_FDN_CHANNELS];
                    let mut adj_wm = [0.0_f64; MAX_FDN_CHANNELS];
                    for ch in 0..fc {
                        g.d_fdn_rad[ch] += gp * y_raw_hist[fb + ch];
                        adj_y_raw[ch] = gp * 0.5 * (f.rad_l[ch] + f.rad_r[ch]);
                        let ptr = t % f.lens[ch];
                        let awin = adj_fdn[f.offsets[ch] + ptr];
                        let gain = if f.lossless_audit { 1.0 } else { f.gain[ch] };
                        let wm = wm_hist[fb + ch];
                        if let Some(&m_idx) = mdl.coupled_modes.get(ch)
                            && m_idx < nm
                            && mdl.bank.is_mode_active(m_idx)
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
                let fv = win.drive_v[t];
                let fh = win.drive_h[t];
                let fl = win.drive_l.get(t).copied().unwrap_or(0.0);
                for m in 0..nm {
                    if !mdl.bank.is_mode_active(m) {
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
                        mdl.bank.a_qq[m],
                        mdl.bank.a_qp[m],
                        mdl.bank.a_pq[m],
                        mdl.bank.a_pp[m],
                    );
                    if !mdl.bank.lossless_audit {
                        g.d_sigma[m] +=
                            -dt * (aq * (aqq * q0 + aqp * p0) + ap * (apq * q0 + app * p0));
                    }
                    adj_q[m] = aqq * aq + apq * ap;
                    adj_p[m] = aqp * aq + app * ap;
                }
            }
            g
        };

        let (p_scale, shared_dot_mean, pre) = if use_shared_rms {
            let mut preds = Vec::new();
            let mut p_sq = 0.0;
            let mut t_sq = 0.0;
            let mut total_n = 0_usize;
            for &win in windows {
                let y = cal.model.forward_3ch_with_aux(
                    win.drive_v,
                    win.drive_h,
                    win.drive_l,
                    win.aux_rad,
                );
                let n = y.len().min(win.target.len());
                p_sq += y[..n].iter().map(|&v| v * v).sum::<f64>();
                t_sq += win.target[..n].iter().map(|&v| v * v).sum::<f64>();
                total_n += n;
                preds.push(y);
            }
            let n_f = total_n.max(1) as f64;
            let ps = (p_sq / n_f + EPS_RMS).sqrt();
            let ts = (t_sq / n_f + EPS_RMS).sqrt();
            let mut dot_sum = 0.0;
            let mut per = Vec::new();
            for (&win, y) in windows.iter().zip(preds.iter()) {
                let n = y.len().min(win.target.len());
                let yn: Vec<f64> = y[..n].iter().map(|&v| v / ps).collect();
                let tn: Vec<f64> = win.target[..n].iter().map(|&v| v / ts).collect();
                let (wl, gn) = ref_mr_stft(&yn, &tn, false);
                spec_loss += inv_w * wl;
                for (&g, &yv) in gn.iter().zip(&yn) {
                    dot_sum += inv_w * g * yv;
                }
                per.push((yn, gn));
            }
            (ps, dot_sum / n_f, Some(per))
        } else {
            (1.0, 0.0, None)
        };

        for (wi, &win) in windows.iter().enumerate() {
            let (wl, rg) = if let Some(ref p) = pre {
                let (ref yn, ref gn) = p[wi];
                let inv_s = 1.0 / p_scale;
                let dl: Vec<f64> = gn
                    .iter()
                    .zip(yn)
                    .map(|(&g, &yv)| (inv_w * g - yv * shared_dot_mean) * inv_s)
                    .collect();
                (0.0, ref_backward(&mut cal.model, win, &dl))
            } else {
                let y = cal.model.forward_3ch_with_aux(
                    win.drive_v,
                    win.drive_h,
                    win.drive_l,
                    win.aux_rad,
                );
                let (wl, dl) = ref_mr_stft(&y, win.target, norm_rms);
                (wl, ref_backward(&mut cal.model, win, &dl))
            };
            let (dv, dh) = if let Some(ref bl) = cal.base_bw_l {
                let nm = cal.baseline.n_modes().min(bl.len()).min(rg.d_bw_l.len());
                let mut dv = rg.d_bw_v.clone();
                let mut dh = rg.d_bw_h.clone();
                for m in 0..nm {
                    let contrib = rg.d_bw_l[m] * bl[m];
                    if contrib == 0.0 {
                        continue;
                    }
                    if cal.baseline.bw_v[m].abs() > 1e-12 {
                        dv[m] += contrib / cal.baseline.bw_v[m];
                    } else if cal.baseline.bw_h[m].abs() > 1e-12 {
                        dh[m] += contrib / cal.baseline.bw_h[m];
                    }
                }
                (dv, dh)
            } else {
                (rg.d_bw_v.clone(), rg.d_bw_h.clone())
            };
            let pg = preset.pullback_gradients(
                &cal.baseline,
                &rg.d_sigma,
                &dv,
                &dh,
                &rg.d_modal_rad,
                &rg.d_fdn_phi,
                &rg.d_fdn_gain,
                &rg.d_fdn_rad,
            );
            let wf = pg.to_flat_vec();
            let gs = if use_shared_rms { 1.0 } else { inv_w };
            if !use_shared_rms {
                spec_loss += inv_w * wl;
            }
            for (dst, &g) in flat_g.iter_mut().zip(&wf) {
                *dst += gs * g;
            }
        }
        let mut reg_loss = 0.0;
        if cal.config.l2_reg > 0.0 {
            let l2 = cal.config.l2_reg;
            for (g, &x) in flat_g.iter_mut().zip(&flat) {
                reg_loss += 0.5 * l2 * x * x;
                *g += l2 * x;
            }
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
        (spec_loss + reg_loss, flat_g)
    }

    fn build_fixture(
        with_fdn: bool,
        with_long: bool,
    ) -> (ModalFdnBpttModel, PassiveBodyBaseline, Vec<f64>) {
        let sr = 48_000.0;
        let nm = 24_usize;
        // Include two modes above 0.44 * sr so Nyquist-culled mode masking is exercised!
        let freqs: Vec<f64> = (0..nm)
            .map(|k| {
                if k >= nm - 2 {
                    23_000.0
                } else {
                    180.0 * (16_000.0_f64 / 180.0).powf(k as f64 / (nm - 3) as f64)
                }
            })
            .collect();
        let sigmas: Vec<f64> = (0..nm).map(|k| 12.0 + 3.0 * k as f64).collect();
        let bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: freqs,
                sigma_s_inv: sigmas,
                inv_mass: vec![1.0; nm],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sr,
        )
        .unwrap();
        let bw_v: Vec<f64> = (0..nm).map(|k| 0.30 / (1.0 + 0.05 * k as f64)).collect();
        let bw_h: Vec<f64> = (0..nm).map(|k| 0.14 / (1.0 + 0.08 * k as f64)).collect();
        let bw_l: Vec<f64> = if with_long {
            (0..nm)
                .map(|k| if k % 2 == 0 { 0.12 } else { -0.09 } * (k as f64 / nm as f64))
                .collect()
        } else {
            vec![0.0; nm]
        };
        let rad_l: Vec<f64> = (0..nm)
            .map(|k| if k % 2 == 0 { 0.42 } else { -0.31 })
            .collect();
        let rad_r: Vec<f64> = (0..nm)
            .map(|k| if k % 2 == 0 { 0.36 } else { -0.27 })
            .collect();
        let modal_rad: Vec<f64> = rad_l
            .iter()
            .zip(&rad_r)
            .map(|(l, r)| 0.5 * (l + r))
            .collect();
        let (fdn, coupled) = if with_fdn {
            let delays: Vec<f64> = (0..8).map(|c| (17 + 7 * c) as f64 / sr).collect();
            let mut fdn = UnitaryFdnBank::new(
                FdnMixerKind::GivensDiffGfdn8 {
                    couple_cos: 0.8,
                    couple_sin: 0.6,
                },
                &delays,
                &[0.32; 8],
                0.0,
                sr,
                96_000.0,
            )
            .unwrap();
            for ch in 0..8 {
                fdn.set_port_angle(ch, 0.09 + 0.012 * ch as f64);
            }
            // Exercise both contiguous prefix and strided (including culled slot 22) coupled layouts.
            let coupled = if with_long {
                (0..8).collect()
            } else {
                vec![0, 3, 6, 9, 12, 15, 18, 22]
            };
            (Some(fdn), coupled)
        } else {
            (None, Vec::new())
        };
        let baseline = PassiveBodyBaseline::from_modal_and_fdn(
            &bank,
            nm,
            &bw_v,
            &bw_h,
            &rad_l,
            &rad_r,
            fdn.as_ref(),
        )
        .unwrap();
        let mut model =
            ModalFdnBpttModel::new(bank, nm, sr, bw_v, bw_h, modal_rad, fdn, coupled).unwrap();
        if with_long {
            model = model.with_longitudinal_admittance(bw_l.clone()).unwrap();
        }
        (model, baseline, bw_l)
    }

    #[test]
    fn fast_cached_parallel_bptt_matches_reference_to_machine_precision() {
        let frames = 512_usize;
        let dv1: Vec<f64> = (0..frames)
            .map(|t| (-0.018 * t as f64).exp() * (0.29 * t as f64).sin())
            .collect();
        let dv2: Vec<f64> = (0..frames)
            .map(|t| (-0.012 * t as f64).exp() * (0.43 * t as f64).cos())
            .collect();
        let dv3: Vec<f64> = (0..frames)
            .map(|t| 0.7 * (-0.025 * t as f64).exp() * (0.19 * t as f64).sin())
            .collect();
        let dh: Vec<f64> = (0..frames)
            .map(|t| 0.35 * (-0.015 * t as f64).exp() * (0.17 * t as f64).cos())
            .collect();
        let dl: Vec<f64> = (0..frames)
            .map(|t| 0.16 * (0.71 * t as f64).sin() * (1.39 * t as f64).cos())
            .collect();
        let aux: Vec<f64> = (0..frames)
            .map(|t| 0.02 * (0.06 * t as f64).sin())
            .collect();
        let tgt1: Vec<f64> = (0..frames)
            .map(|t| 0.09 * (0.21 * t as f64).sin() + 0.03 * (0.93 * t as f64).cos())
            .collect();
        let tgt2: Vec<f64> = (0..frames)
            .map(|t| 0.07 * (0.37 * t as f64).cos() + 0.02 * (1.11 * t as f64).sin())
            .collect();
        let tgt3: Vec<f64> = (0..frames)
            .map(|t| 0.08 * (0.14 * t as f64).sin() + 0.025 * (0.67 * t as f64).cos())
            .collect();

        // Exercise both fused (fft_sizes containing 256) and standalone attack transient paths,
        // with & without FDN, with & without 3ch longitudinal drive, and normalized vs raw RMS.
        let cases = [
            (true, true, vec![128, 256], true, 0.55),
            (true, false, vec![128, 256], true, 0.35),
            (false, true, vec![128], true, 0.45),
            (false, false, vec![128, 256], false, 0.35),
        ];
        for (with_fdn, with_long, fft_sizes, norm_rms, w_att) in cases {
            let (model, baseline, bw_l) = build_fixture(with_fdn, with_long);
            let mut preset = PassiveBodyBpttPreset::identity(
                "parity",
                &baseline,
                10,
                5,
                PassiveBodyBpttBounds::default(),
            )
            .unwrap();
            let mut flat = preset.to_flat_vec();
            for (i, v) in flat.iter_mut().enumerate() {
                *v = 0.22 * ((i as f64) * 0.73).sin();
            }
            preset.copy_from_flat_slice(&flat).unwrap();

            let cfg_ref = Stage2BpttConfig {
                steps: 4,
                fft_sizes: fft_sizes.clone(),
                normalize_rms: norm_rms,
                weight_attack_transient: w_att,
                threads: 1,
                ..Stage2BpttConfig::default()
            };
            let cfg_par = Stage2BpttConfig {
                threads: 3,
                ..cfg_ref.clone()
            };
            let mut cal_ref =
                Stage2BodyBpttCalibrator::new(model.clone(), baseline.clone(), cfg_ref).unwrap();
            let mut cal_par = Stage2BodyBpttCalibrator::new(model, baseline, cfg_par).unwrap();
            if with_long {
                cal_ref = cal_ref.with_longitudinal_baseline(bw_l.clone()).unwrap();
                cal_par = cal_par.with_longitudinal_baseline(bw_l).unwrap();
            }

            let empty: &[f64] = &[];
            let dl_s = if with_long { dl.as_slice() } else { empty };
            let wins = [
                Stage2BpttWindow {
                    drive_v: &dv1,
                    drive_h: &dh,
                    drive_l: dl_s,
                    aux_rad: &aux,
                    target: &tgt1,
                },
                Stage2BpttWindow {
                    drive_v: &dv2,
                    drive_h: &dh,
                    drive_l: dl_s,
                    aux_rad: &aux,
                    target: &tgt2,
                },
                Stage2BpttWindow {
                    drive_v: &dv3,
                    drive_h: &dh,
                    drive_l: dl_s,
                    aux_rad: &aux,
                    target: &tgt3,
                },
            ];

            let (ref_loss, ref_g) = ref_loss_and_grad(&mut cal_ref, &preset, &wins);
            let (par_loss, par_g) = cal_par
                .loss_and_preset_grad_windows(&preset, &wins)
                .unwrap();
            assert!(
                (ref_loss - par_loss).abs() < 1e-12,
                "loss mismatch ({with_fdn},{with_long},{fft_sizes:?},{norm_rms}): ref={ref_loss} par={par_loss}"
            );
            let max_g_diff = ref_g
                .iter()
                .zip(&par_g)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_g_diff < 1e-12,
                "grad mismatch ({with_fdn},{with_long},{fft_sizes:?},{norm_rms}): max_abs_diff={max_g_diff:.3e}"
            );

            let fd_rep = cal_par
                .verify_preset_central_fd_windows(&preset, &wins, 1e-5, 1e-6)
                .unwrap();
            assert!(
                fd_rep.passed,
                "FD check failed ({with_fdn},{with_long},{fft_sizes:?},{norm_rms}): max_rel_err={:.3e} {:?}",
                fd_rep.max_rel_err, fd_rep.checks
            );

            // Also verify multi-step optimize_windows produces identical trajectory at threads=1 vs 3.
            let mut cal_seq = cal_par.clone();
            cal_seq.config.threads = 1;
            let r_seq = cal_seq.optimize_windows(&preset, &wins).unwrap();
            let r_par = cal_par.optimize_windows(&preset, &wins).unwrap();
            assert_eq!(r_seq.loss_history.len(), r_par.loss_history.len());
            for (ls, lp) in r_seq.loss_history.iter().zip(&r_par.loss_history) {
                assert!((ls - lp).abs() < 1e-12, "opt loss diff: {ls} vs {lp}");
            }
            let max_p_diff = r_seq
                .preset
                .to_flat_vec()
                .iter()
                .zip(r_par.preset.to_flat_vec())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_p_diff < 1e-12, "opt preset diff: {max_p_diff:.3e}");
        }

        // Verify Stage2BpttConfig backward-compatible serde deserialization without `threads`.
        let legacy_json = r#"{
            "steps": 12,
            "learning_rate": 0.02,
            "beta1": 0.9,
            "beta2": 0.999,
            "l2_reg": 0.0001,
            "fft_sizes": [256, 512],
            "weight_envelope": 0.5,
            "normalize_rms": true,
            "latent_bound": 6.0
        }"#;
        let parsed: Stage2BpttConfig = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(parsed.threads, 1);
    }
}
