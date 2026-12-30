//! Reusable, model-driven Stage-2 passive vibroacoustic operator bundle for
//! coupled [`ModalBank`] + optional [`UnitaryFdnBank`] radiating bodies.
//!
//! # Information Hiding & Invariants
//! - **Hides**: Normalized log-frequency Gaussian RBF basis evaluation, $C^\infty$ smooth
//!   passive projection (`sigma > 0`, bounded admittance/radiation, `0 < phi < pi/4`,
//!   `0 < gain < 1`), exact identity initialization around any physical SI baseline, and
//!   analytical reverse-mode chain-rule pullback from raw per-mode/per-channel gradients.
//! - **Contract**: Parameter dimensionality `D = 3 * n_freq_knots + n_parity_knots + 3 * fdn_channels`
//!   is strictly model-driven (zero hardcoded parameter count quota — a small bar or reed can
//!   use few knots while a complex wooden corpus or multi-register organ can use many). Every
//!   projected operator is strictly passive by construction for all finite latent coordinates.
//! - **Failure**: Constructors and validators return `Err(&'static str)` on non-finite values,
//!   empty modal baselines, or invalid passivity bounds; projection and pullback are infallible.

use crate::phs::{ModalBank, PassiveSubsystem, UnitaryFdnBank};
use serde::{Deserialize, Serialize};
use std::f64::consts::FRAC_PI_4;

/// Strictly passive projection bounds for [`PassiveBodyBpttPreset`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PassiveBodyBpttBounds {
    /// Lowest RBF knot frequency in hertz (`> 0`).
    pub f_min_hz: f64,
    /// Highest RBF knot frequency in hertz (`> f_min_hz`).
    pub f_max_hz: f64,
    /// Gaussian RBF width in natural-log frequency units (`<= 0` selects automatic overlap width).
    pub rbf_width: f64,
    /// Minimum passive modal decay rate `sigma_min > 0` (`s^-1`).
    pub sigma_min_s_inv: f64,
    /// Maximum passive modal decay rate `sigma_max > sigma_min` (`s^-1`).
    pub sigma_max_s_inv: f64,
    /// Maximum symmetric log-scale modulation for modal driving-point admittance (`> 0`).
    pub max_admittance_log: f64,
    /// Maximum symmetric log-scale modulation for modal radiation gain (`> 0`).
    pub max_rad_log: f64,
    /// Lower bound on FDN Givens wave-port coupling angle (`rad`, `>= 0`).
    pub fdn_phi_min_rad: f64,
    /// Upper bound on FDN Givens wave-port coupling angle (`rad`, strictly `< pi / 4`).
    pub fdn_phi_max_rad: f64,
    /// Lower bound on FDN per-channel passive feedback gain (`> 0`).
    pub fdn_gain_min: f64,
    /// Upper bound on FDN per-channel passive feedback gain (strictly `< 1.0`).
    pub fdn_gain_max: f64,
    /// Maximum symmetric log-scale modulation for FDN radiation weights (`> 0`).
    pub max_fdn_rad_log: f64,
}

impl Default for PassiveBodyBpttBounds {
    fn default() -> Self {
        Self {
            f_min_hz: 60.0,
            f_max_hz: 14_000.0,
            rbf_width: 0.0,
            sigma_min_s_inv: 0.25,
            sigma_max_s_inv: 18_000.0,
            max_admittance_log: 1.8,
            max_rad_log: 1.8,
            fdn_phi_min_rad: 1e-4,
            fdn_phi_max_rad: 0.70,
            fdn_gain_min: 0.05,
            fdn_gain_max: 0.9999,
            max_fdn_rad_log: 1.8,
        }
    }
}

impl PassiveBodyBpttBounds {
    /// Validates strict passivity and finiteness of all projection bounds.
    pub fn validate(&self) -> Result<(), &'static str> {
        let all_finite = self.f_min_hz.is_finite()
            && self.f_max_hz.is_finite()
            && self.rbf_width.is_finite()
            && self.sigma_min_s_inv.is_finite()
            && self.sigma_max_s_inv.is_finite()
            && self.max_admittance_log.is_finite()
            && self.max_rad_log.is_finite()
            && self.fdn_phi_min_rad.is_finite()
            && self.fdn_phi_max_rad.is_finite()
            && self.fdn_gain_min.is_finite()
            && self.fdn_gain_max.is_finite()
            && self.max_fdn_rad_log.is_finite();
        if !all_finite {
            return Err("PassiveBodyBpttBounds contains non-finite value");
        }
        if self.f_min_hz <= 0.0 || self.f_max_hz <= self.f_min_hz {
            return Err("PassiveBodyBpttBounds requires 0 < f_min_hz < f_max_hz");
        }
        if self.sigma_min_s_inv <= 0.0 || self.sigma_max_s_inv <= self.sigma_min_s_inv {
            return Err("PassiveBodyBpttBounds requires 0 < sigma_min < sigma_max");
        }
        if self.max_admittance_log <= 0.0
            || self.max_rad_log <= 0.0
            || self.max_fdn_rad_log <= 0.0
        {
            return Err("PassiveBodyBpttBounds log-scale spans must be > 0");
        }
        if self.fdn_phi_min_rad < 0.0
            || self.fdn_phi_max_rad <= self.fdn_phi_min_rad
            || self.fdn_phi_max_rad >= FRAC_PI_4
        {
            return Err("PassiveBodyBpttBounds requires 0 <= fdn_phi_min < fdn_phi_max < pi/4");
        }
        if self.fdn_gain_min <= 0.0
            || self.fdn_gain_max <= self.fdn_gain_min
            || self.fdn_gain_max >= 1.0
        {
            return Err("PassiveBodyBpttBounds requires 0 < fdn_gain_min < fdn_gain_max < 1");
        }
        Ok(())
    }
}

/// Physical SI baseline radiating-body operators around which a [`PassiveBodyBpttPreset`] modulates.
#[derive(Clone, Debug)]
pub struct PassiveBodyBaseline {
    /// Modal frequencies in hertz (`[n_modes]`).
    pub freq_hz: Vec<f64>,
    /// Baseline passive modal decay rates `sigma_s_inv` (`[n_modes]`, `> 0`).
    pub sigma_s_inv: Vec<f64>,
    /// Baseline vertical driving-point admittance weights (`[n_modes]`).
    pub bw_v: Vec<f64>,
    /// Baseline horizontal driving-point admittance weights (`[n_modes]`).
    pub bw_h: Vec<f64>,
    /// Baseline left stereo modal radiation weights (`[n_modes]`).
    pub rad_l: Vec<f64>,
    /// Baseline right stereo modal radiation weights (`[n_modes]`).
    pub rad_r: Vec<f64>,
    /// Baseline FDN Givens wave-port angles in radians (`[fdn_channels]`).
    pub fdn_phi: Vec<f64>,
    /// Baseline FDN passive per-channel feedback gains (`[fdn_channels]`).
    pub fdn_gain: Vec<f64>,
    /// Baseline FDN left stereo radiation tap weights (`[fdn_channels]`).
    pub fdn_rad_l: Vec<f64>,
    /// Baseline FDN right stereo radiation tap weights (`[fdn_channels]`).
    pub fdn_rad_r: Vec<f64>,
}

impl PassiveBodyBaseline {
    /// Captures a baseline snapshot directly from a live [`ModalBank`], its drive/radiation
    /// slices, and an optional [`UnitaryFdnBank`].
    pub fn from_modal_and_fdn(
        bank: &ModalBank,
        n_modes: usize,
        bw_v: &[f64],
        bw_h: &[f64],
        rad_l: &[f64],
        rad_r: &[f64],
        fdn: Option<&UnitaryFdnBank>,
    ) -> Result<Self, &'static str> {
        if n_modes == 0 || n_modes > bank.padded_len {
            return Err("PassiveBodyBaseline requires 1 <= n_modes <= bank.padded_len");
        }
        if bw_v.len() < n_modes
            || bw_h.len() < n_modes
            || rad_l.len() < n_modes
            || rad_r.len() < n_modes
        {
            return Err("PassiveBodyBaseline drive/radiation slices shorter than n_modes");
        }
        let (fdn_phi, fdn_gain, fdn_rad_l, fdn_rad_r) = if let Some(f) = fdn {
            let mut phi = Vec::with_capacity(f.channels);
            for ch in 0..f.channels {
                phi.push(f.sin_port[ch].atan2(f.cos_port[ch]).abs());
            }
            (
                phi,
                f.gain[..f.channels].to_vec(),
                f.rad_l[..f.channels].to_vec(),
                f.rad_r[..f.channels].to_vec(),
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
        Ok(Self {
            freq_hz: bank.freq_hz[..n_modes].to_vec(),
            sigma_s_inv: bank.sigma_s_inv[..n_modes].to_vec(),
            bw_v: bw_v[..n_modes].to_vec(),
            bw_h: bw_h[..n_modes].to_vec(),
            rad_l: rad_l[..n_modes].to_vec(),
            rad_r: rad_r[..n_modes].to_vec(),
            fdn_phi,
            fdn_gain,
            fdn_rad_l,
            fdn_rad_r,
        })
    }

    /// Number of logical modes in this baseline.
    #[inline]
    pub fn n_modes(&self) -> usize {
        self.freq_hz.len()
    }

    /// Number of FDN channels in this baseline (`0` if no FDN).
    #[inline]
    pub fn fdn_channels(&self) -> usize {
        self.fdn_gain.len()
    }

    /// Mono modal radiation average `0.5 * (rad_l + rad_r)`.
    pub fn modal_rad_mono(&self) -> Vec<f64> {
        self.rad_l
            .iter()
            .zip(&self.rad_r)
            .map(|(&l, &r)| 0.5 * (l + r))
            .collect()
    }
}

/// Strictly passive projected modal + FDN operators ready to apply to any radiating body.
#[derive(Clone, Debug, PartialEq)]
pub struct PassiveBodyOperators {
    /// Projected strictly passive modal decay rates `sigma_s_inv > 0` (`[n_modes]`).
    pub sigma_s_inv: Vec<f64>,
    /// Projected vertical driving-point admittance weights (`[n_modes]`).
    pub bw_v: Vec<f64>,
    /// Projected horizontal driving-point admittance weights (`[n_modes]`).
    pub bw_h: Vec<f64>,
    /// Projected left stereo modal radiation weights (`[n_modes]`).
    pub rad_l: Vec<f64>,
    /// Projected right stereo modal radiation weights (`[n_modes]`).
    pub rad_r: Vec<f64>,
    /// Projected mono modal radiation weights `0.5 * (rad_l + rad_r)` (`[n_modes]`).
    pub modal_rad_mono: Vec<f64>,
    /// Projected FDN Givens wave-port angles in `(0, pi / 4)` (`[fdn_channels]`).
    pub fdn_phi: Vec<f64>,
    /// Projected FDN passive feedback gains in `(0, 1)` (`[fdn_channels]`).
    pub fdn_gain: Vec<f64>,
    /// Projected FDN left stereo radiation tap weights (`[fdn_channels]`).
    pub fdn_rad_l: Vec<f64>,
    /// Projected FDN right stereo radiation tap weights (`[fdn_channels]`).
    pub fdn_rad_r: Vec<f64>,
    /// Projected FDN mono radiation tap weights (`[fdn_channels]`).
    pub fdn_rad_mono: Vec<f64>,
}

/// Analytical gradients of a scalar loss with respect to [`PassiveBodyBpttPreset`] coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct PassiveBodyBpttGradients {
    /// `dL / d(damp_knots[b])`.
    pub d_damp_knots: Vec<f64>,
    /// `dL / d(admittance_knots[b])`.
    pub d_admittance_knots: Vec<f64>,
    /// `dL / d(rad_gain_knots[b])`.
    pub d_rad_gain_knots: Vec<f64>,
    /// `dL / d(rad_parity_knots[p])`.
    pub d_rad_parity_knots: Vec<f64>,
    /// `dL / d(fdn_phi_logits[ch])`.
    pub d_fdn_phi_logits: Vec<f64>,
    /// `dL / d(fdn_gain_logits[ch])`.
    pub d_fdn_gain_logits: Vec<f64>,
    /// `dL / d(fdn_rad_log[ch])`.
    pub d_fdn_rad_log: Vec<f64>,
}

impl PassiveBodyBpttGradients {
    /// Packs all gradient groups into a single flat vector matching [`PassiveBodyBpttPreset::to_flat_vec`].
    pub fn to_flat_vec(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(
            self.d_damp_knots.len()
                + self.d_admittance_knots.len()
                + self.d_rad_gain_knots.len()
                + self.d_rad_parity_knots.len()
                + self.d_fdn_phi_logits.len()
                + self.d_fdn_gain_logits.len()
                + self.d_fdn_rad_log.len(),
        );
        out.extend_from_slice(&self.d_damp_knots);
        out.extend_from_slice(&self.d_admittance_knots);
        out.extend_from_slice(&self.d_rad_gain_knots);
        out.extend_from_slice(&self.d_rad_parity_knots);
        out.extend_from_slice(&self.d_fdn_phi_logits);
        out.extend_from_slice(&self.d_fdn_gain_logits);
        out.extend_from_slice(&self.d_fdn_rad_log);
        out
    }
}

/// JSON-serializable, strictly passive Stage-2 vibroacoustic BPTT preset usable by any
/// Amphion instrument family (`membranophones`, `chordophones`, `idiophones`, `keyboard`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassiveBodyBpttPreset {
    /// Instrument identifier (e.g., `"violin"`, `"snare"`, `"marimba"`).
    pub instrument: String,
    /// Strictly passive projection bounds governing all mapped operators.
    pub bounds: PassiveBodyBpttBounds,
    /// Log-frequency RBF knots modulating modal damping `sigma_s_inv` (`[n_freq_knots]`).
    pub damp_knots: Vec<f64>,
    /// Log-frequency RBF knots modulating modal driving-point admittance (`[n_freq_knots]`).
    pub admittance_knots: Vec<f64>,
    /// Log-frequency RBF knots modulating modal radiation efficiency (`[n_freq_knots]`).
    pub rad_gain_knots: Vec<f64>,
    /// Optional odd/even modal dipole parity knots sculpting pole-zero body formants (`[n_parity_knots]`).
    pub rad_parity_knots: Vec<f64>,
    /// Per-channel FDN Givens wave-port angle logits (`[fdn_channels]`).
    pub fdn_phi_logits: Vec<f64>,
    /// Per-channel FDN passive feedback gain logits (`[fdn_channels]`).
    pub fdn_gain_logits: Vec<f64>,
    /// Per-channel FDN radiation log-scale weights (`[fdn_channels]`).
    pub fdn_rad_log: Vec<f64>,
}

impl PassiveBodyBpttPreset {
    /// Constructs a zero-centered identity preset reproducing `baseline` upon [`Self::project`].
    ///
    /// Every coordinate initializes to `0.0` (zero deviation from the physical SI baseline),
    /// so L2 regularization and symmetric latent bounds act uniformly around `baseline` across
    /// all 7 operator groups. Knot counts `n_freq_knots >= 1` and `n_parity_knots >= 0` are
    /// chosen freely per instrument physical complexity (zero fixed dimension quota).
    pub fn identity(
        instrument: impl Into<String>,
        baseline: &PassiveBodyBaseline,
        n_freq_knots: usize,
        n_parity_knots: usize,
        bounds: PassiveBodyBpttBounds,
    ) -> Result<Self, &'static str> {
        bounds.validate()?;
        if n_freq_knots == 0 {
            return Err("PassiveBodyBpttPreset requires n_freq_knots >= 1");
        }
        let fc = baseline.fdn_channels();
        Ok(Self {
            instrument: instrument.into(),
            bounds,
            damp_knots: vec![0.0; n_freq_knots],
            admittance_knots: vec![0.0; n_freq_knots],
            rad_gain_knots: vec![0.0; n_freq_knots],
            rad_parity_knots: vec![0.0; n_parity_knots],
            fdn_phi_logits: vec![0.0; fc],
            fdn_gain_logits: vec![0.0; fc],
            fdn_rad_log: vec![0.0; fc],
        })
    }

    /// Total number of model-driven Stage-2 BPTT coordinates in this preset.
    #[inline]
    pub fn param_count(&self) -> usize {
        self.damp_knots.len()
            + self.admittance_knots.len()
            + self.rad_gain_knots.len()
            + self.rad_parity_knots.len()
            + self.fdn_phi_logits.len()
            + self.fdn_gain_logits.len()
            + self.fdn_rad_log.len()
    }

    /// Validates internal dimension consistency, finiteness, and passivity bounds.
    pub fn validate(&self) -> Result<(), &'static str> {
        self.bounds.validate()?;
        let nf = self.damp_knots.len();
        if nf == 0 || self.admittance_knots.len() != nf || self.rad_gain_knots.len() != nf {
            return Err("PassiveBodyBpttPreset frequency knot arrays must be non-empty and equal length");
        }
        let fc = self.fdn_phi_logits.len();
        if self.fdn_gain_logits.len() != fc || self.fdn_rad_log.len() != fc {
            return Err("PassiveBodyBpttPreset FDN arrays must have equal length");
        }
        let all_finite = self
            .damp_knots
            .iter()
            .chain(&self.admittance_knots)
            .chain(&self.rad_gain_knots)
            .chain(&self.rad_parity_knots)
            .chain(&self.fdn_phi_logits)
            .chain(&self.fdn_gain_logits)
            .chain(&self.fdn_rad_log)
            .all(|v| v.is_finite());
        if !all_finite {
            return Err("PassiveBodyBpttPreset contains non-finite coordinate");
        }
        Ok(())
    }

    /// Packs all latent coordinates into a single flat vector for vectorized optimization.
    pub fn to_flat_vec(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.param_count());
        out.extend_from_slice(&self.damp_knots);
        out.extend_from_slice(&self.admittance_knots);
        out.extend_from_slice(&self.rad_gain_knots);
        out.extend_from_slice(&self.rad_parity_knots);
        out.extend_from_slice(&self.fdn_phi_logits);
        out.extend_from_slice(&self.fdn_gain_logits);
        out.extend_from_slice(&self.fdn_rad_log);
        out
    }

    /// Unpacks a flat parameter vector back into this preset in place.
    pub fn copy_from_flat_slice(&mut self, flat: &[f64]) -> Result<(), &'static str> {
        if flat.len() != self.param_count() {
            return Err("flat parameter length mismatch for PassiveBodyBpttPreset");
        }
        if !flat.iter().all(|v| v.is_finite()) {
            return Err("flat parameter slice contains non-finite value");
        }
        let mut off = 0_usize;
        let mut take = |dst: &mut [f64]| {
            dst.copy_from_slice(&flat[off..off + dst.len()]);
            off += dst.len();
        };
        take(&mut self.damp_knots);
        take(&mut self.admittance_knots);
        take(&mut self.rad_gain_knots);
        take(&mut self.rad_parity_knots);
        take(&mut self.fdn_phi_logits);
        take(&mut self.fdn_gain_logits);
        take(&mut self.fdn_rad_log);
        Ok(())
    }

    /// Evaluates strictly passive projected `(sigma_s_inv, adm_scale, rad_scale)` for one mode
    /// `(mode_index, freq_hz, base_sigma)` using O(1) stack memory and zero heap allocations.
    ///
    /// Matches [`Self::project`] identically for arbitrary knot counts, enabling real-time
    /// audio-thread `prepare()` / `set_macros()` overlays across all instrument families.
    pub fn project_mode_operators(
        &self,
        mode_index: usize,
        freq_hz: f64,
        base_sigma: f64,
    ) -> (f64, f64, f64) {
        let nf = self.damp_knots.len();
        if nf == 0 {
            return (base_sigma, 1.0, 1.0);
        }
        let b = &self.bounds;
        let width_f = effective_rbf_width(b, nf);
        let lf = freq_hz.max(1.0).clamp(b.f_min_hz, b.f_max_hz).ln();
        let l0 = b.f_min_hz.ln();
        let l1 = b.f_max_hz.ln();
        let (z_damp, z_adm, mut z_rad) = if nf == 1 {
            (
                self.damp_knots[0],
                self.admittance_knots[0],
                self.rad_gain_knots[0],
            )
        } else {
            let inv_w = 1.0 / width_f.max(1e-4);
            let denom = (nf - 1) as f64;
            let (mut sw, mut sd, mut sa, mut sr) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for k in 0..nf {
                let c = l0 + (l1 - l0) * (k as f64) / denom;
                let d = (lf - c) * inv_w;
                let w = (-0.5 * d * d).exp();
                sw += w;
                sd += w * self.damp_knots[k];
                sa += w * self.admittance_knots[k];
                sr += w * self.rad_gain_knots[k];
            }
            let inv_s = 1.0 / sw.max(1e-30);
            (sd * inv_s, sa * inv_s, sr * inv_s)
        };
        let np = self.rad_parity_knots.len();
        if np > 0 {
            let z_par = if np == 1 {
                self.rad_parity_knots[0]
            } else {
                let width_p = effective_rbf_width(b, np);
                let inv_w = 1.0 / width_p.max(1e-4);
                let denom = (np - 1) as f64;
                let (mut sw, mut sp) = (0.0_f64, 0.0_f64);
                for (k, &knot) in self.rad_parity_knots.iter().enumerate() {
                    let c = l0 + (l1 - l0) * (k as f64) / denom;
                    let d = (lf - c) * inv_w;
                    let w = (-0.5 * d * d).exp();
                    sw += w;
                    sp += w * knot;
                }
                sp / sw.max(1e-30)
            };
            z_rad += mode_dipole_parity(mode_index) * z_par;
        }
        let p_sig0 = (base_sigma - b.sigma_min_s_inv) / (b.sigma_max_s_inv - b.sigma_min_s_inv);
        let sig_m = b.sigma_min_s_inv
            + (b.sigma_max_s_inv - b.sigma_min_s_inv) * sigmoid(inv_sigmoid(p_sig0) + z_damp);
        let adm_scale = bounded_exp(z_adm, b.max_admittance_log);
        let rad_scale = bounded_exp(z_rad, b.max_rad_log);
        (sig_m, adm_scale, rad_scale)
    }

    /// Evaluates strictly passive projected `(fdn_phi_rad, fdn_gain, fdn_rad_scale)` for one
    /// FDN channel `ch` around `(base_phi, base_gain)` with zero heap allocations.
    #[inline]
    pub fn project_fdn_channel(&self, ch: usize, base_phi: f64, base_gain: f64) -> (f64, f64, f64) {
        if ch >= self.fdn_phi_logits.len() {
            return (base_phi, base_gain, 1.0);
        }
        let b = &self.bounds;
        let phi_span = b.fdn_phi_max_rad - b.fdn_phi_min_rad;
        let gain_span = b.fdn_gain_max - b.fdn_gain_min;
        let p_phi0 = (base_phi - b.fdn_phi_min_rad) / phi_span;
        let phi = b.fdn_phi_min_rad
            + phi_span * sigmoid(inv_sigmoid(p_phi0) + self.fdn_phi_logits[ch]);
        let p_gain0 = (base_gain - b.fdn_gain_min) / gain_span;
        let gain = b.fdn_gain_min
            + gain_span * sigmoid(inv_sigmoid(p_gain0) + self.fdn_gain_logits[ch]);
        let rad_scale = bounded_exp(self.fdn_rad_log[ch], b.max_fdn_rad_log);
        (phi, gain, rad_scale)
    }

    /// Projects latent coordinates onto strictly passive modal and FDN physical operators.
    pub fn project(&self, baseline: &PassiveBodyBaseline) -> PassiveBodyOperators {
        let nm = baseline.n_modes();
        let nf = self.damp_knots.len();
        let np = self.rad_parity_knots.len();
        let fc = self.fdn_phi_logits.len().min(baseline.fdn_channels());
        let b = &self.bounds;
        let width_f = effective_rbf_width(b, nf);
        let width_p = effective_rbf_width(b, np.max(1));

        let mut sigma_s_inv = Vec::with_capacity(nm);
        let mut bw_v = Vec::with_capacity(nm);
        let mut bw_h = Vec::with_capacity(nm);
        let mut rad_l = Vec::with_capacity(nm);
        let mut rad_r = Vec::with_capacity(nm);
        let mut modal_rad_mono = Vec::with_capacity(nm);
        let mut wf = vec![0.0_f64; nf];
        let mut wp = vec![0.0_f64; np];

        for m in 0..nm {
            let f_hz = baseline.freq_hz[m].max(1.0);
            fill_log_rbf_weights(f_hz, b.f_min_hz, b.f_max_hz, width_f, &mut wf);
            let mut z_damp = 0.0_f64;
            let mut z_adm = 0.0_f64;
            let mut z_rad = 0.0_f64;
            for k in 0..nf {
                let w = wf[k];
                z_damp += w * self.damp_knots[k];
                z_adm += w * self.admittance_knots[k];
                z_rad += w * self.rad_gain_knots[k];
            }
            if np > 0 {
                fill_log_rbf_weights(f_hz, b.f_min_hz, b.f_max_hz, width_p, &mut wp);
                let parity = mode_dipole_parity(m);
                let mut z_par = 0.0_f64;
                for k in 0..np {
                    z_par += wp[k] * self.rad_parity_knots[k];
                }
                z_rad += parity * z_par;
            }
            let p_sig0 = (baseline.sigma_s_inv[m] - b.sigma_min_s_inv)
                / (b.sigma_max_s_inv - b.sigma_min_s_inv);
            let sig_m = b.sigma_min_s_inv
                + (b.sigma_max_s_inv - b.sigma_min_s_inv) * sigmoid(inv_sigmoid(p_sig0) + z_damp);
            let adm_scale = bounded_exp(z_adm, b.max_admittance_log);
            let rad_scale = bounded_exp(z_rad, b.max_rad_log);

            sigma_s_inv.push(sig_m);
            bw_v.push(baseline.bw_v[m] * adm_scale);
            bw_h.push(baseline.bw_h[m] * adm_scale);
            let rl = baseline.rad_l[m] * rad_scale;
            let rr = baseline.rad_r[m] * rad_scale;
            rad_l.push(rl);
            rad_r.push(rr);
            modal_rad_mono.push(0.5 * (rl + rr));
        }

        let mut fdn_phi = Vec::with_capacity(fc);
        let mut fdn_gain = Vec::with_capacity(fc);
        let mut fdn_rad_l = Vec::with_capacity(fc);
        let mut fdn_rad_r = Vec::with_capacity(fc);
        let mut fdn_rad_mono = Vec::with_capacity(fc);
        let phi_span = b.fdn_phi_max_rad - b.fdn_phi_min_rad;
        let gain_span = b.fdn_gain_max - b.fdn_gain_min;
        for ch in 0..fc {
            let p_phi0 = (baseline.fdn_phi[ch] - b.fdn_phi_min_rad) / phi_span;
            let phi =
                b.fdn_phi_min_rad + phi_span * sigmoid(inv_sigmoid(p_phi0) + self.fdn_phi_logits[ch]);
            let p_gain0 = (baseline.fdn_gain[ch] - b.fdn_gain_min) / gain_span;
            let gain =
                b.fdn_gain_min + gain_span * sigmoid(inv_sigmoid(p_gain0) + self.fdn_gain_logits[ch]);
            let r_scale = bounded_exp(self.fdn_rad_log[ch], b.max_fdn_rad_log);
            let rl = baseline.fdn_rad_l[ch] * r_scale;
            let rr = baseline.fdn_rad_r[ch] * r_scale;
            fdn_phi.push(phi);
            fdn_gain.push(gain);
            fdn_rad_l.push(rl);
            fdn_rad_r.push(rr);
            fdn_rad_mono.push(0.5 * (rl + rr));
        }

        PassiveBodyOperators {
            sigma_s_inv,
            bw_v,
            bw_h,
            rad_l,
            rad_r,
            modal_rad_mono,
            fdn_phi,
            fdn_gain,
            fdn_rad_l,
            fdn_rad_r,
            fdn_rad_mono,
        }
    }

    /// Exact analytical reverse-mode chain-rule pullback from raw per-mode/per-channel gradients
    /// (e.g. `ModalFdnBpttModel::forward_and_backward`) back to [`PassiveBodyBpttGradients`].
    #[allow(clippy::too_many_arguments)]
    pub fn pullback_gradients(
        &self,
        baseline: &PassiveBodyBaseline,
        d_sigma: &[f64],
        d_bw_v: &[f64],
        d_bw_h: &[f64],
        d_modal_rad_mono: &[f64],
        d_fdn_phi: &[f64],
        d_fdn_gain: &[f64],
        d_fdn_rad_mono: &[f64],
    ) -> PassiveBodyBpttGradients {
        let nm = baseline
            .n_modes()
            .min(d_sigma.len())
            .min(d_bw_v.len())
            .min(d_bw_h.len())
            .min(d_modal_rad_mono.len());
        let nf = self.damp_knots.len();
        let np = self.rad_parity_knots.len();
        let fc = self
            .fdn_phi_logits
            .len()
            .min(baseline.fdn_channels())
            .min(d_fdn_phi.len())
            .min(d_fdn_gain.len())
            .min(d_fdn_rad_mono.len());
        let b = &self.bounds;
        let width_f = effective_rbf_width(b, nf);
        let width_p = effective_rbf_width(b, np.max(1));

        let mut d_damp_knots = vec![0.0_f64; nf];
        let mut d_admittance_knots = vec![0.0_f64; nf];
        let mut d_rad_gain_knots = vec![0.0_f64; nf];
        let mut d_rad_parity_knots = vec![0.0_f64; np];
        let mut wf = vec![0.0_f64; nf];
        let mut wp = vec![0.0_f64; np];

        let sig_span = b.sigma_max_s_inv - b.sigma_min_s_inv;
        for m in 0..nm {
            let f_hz = baseline.freq_hz[m].max(1.0);
            fill_log_rbf_weights(f_hz, b.f_min_hz, b.f_max_hz, width_f, &mut wf);
            let mut z_damp = 0.0_f64;
            let mut z_adm = 0.0_f64;
            let mut z_rad = 0.0_f64;
            for k in 0..nf {
                let w = wf[k];
                z_damp += w * self.damp_knots[k];
                z_adm += w * self.admittance_knots[k];
                z_rad += w * self.rad_gain_knots[k];
            }
            let parity = mode_dipole_parity(m);
            if np > 0 {
                fill_log_rbf_weights(f_hz, b.f_min_hz, b.f_max_hz, width_p, &mut wp);
                let mut z_par = 0.0_f64;
                for k in 0..np {
                    z_par += wp[k] * self.rad_parity_knots[k];
                }
                z_rad += parity * z_par;
            }

            let p_sig0 = (baseline.sigma_s_inv[m] - b.sigma_min_s_inv) / sig_span;
            let (_, d_sig_dz) = sigmoid_and_deriv(inv_sigmoid(p_sig0) + z_damp);
            let d_z_damp = d_sigma[m] * sig_span * d_sig_dz;

            let (_, d_adm_dz) = bounded_exp_and_deriv(z_adm, b.max_admittance_log);
            let d_z_adm =
                (d_bw_v[m] * baseline.bw_v[m] + d_bw_h[m] * baseline.bw_h[m]) * d_adm_dz;

            let (_, d_rad_dz) = bounded_exp_and_deriv(z_rad, b.max_rad_log);
            let rad_mono0 = 0.5 * (baseline.rad_l[m] + baseline.rad_r[m]);
            let d_z_rad = d_modal_rad_mono[m] * rad_mono0 * d_rad_dz;

            for k in 0..nf {
                let w = wf[k];
                d_damp_knots[k] += w * d_z_damp;
                d_admittance_knots[k] += w * d_z_adm;
                d_rad_gain_knots[k] += w * d_z_rad;
            }
            if np > 0 {
                let d_z_par = d_z_rad * parity;
                for k in 0..np {
                    d_rad_parity_knots[k] += wp[k] * d_z_par;
                }
            }
        }

        let phi_span = b.fdn_phi_max_rad - b.fdn_phi_min_rad;
        let gain_span = b.fdn_gain_max - b.fdn_gain_min;
        let mut d_fdn_phi_logits = vec![0.0_f64; self.fdn_phi_logits.len()];
        let mut d_fdn_gain_logits = vec![0.0_f64; self.fdn_gain_logits.len()];
        let mut d_fdn_rad_log = vec![0.0_f64; self.fdn_rad_log.len()];
        for ch in 0..fc {
            let p_phi0 = (baseline.fdn_phi[ch] - b.fdn_phi_min_rad) / phi_span;
            let (_, d_phi_dz) = sigmoid_and_deriv(inv_sigmoid(p_phi0) + self.fdn_phi_logits[ch]);
            d_fdn_phi_logits[ch] = d_fdn_phi[ch] * phi_span * d_phi_dz;

            let p_gain0 = (baseline.fdn_gain[ch] - b.fdn_gain_min) / gain_span;
            let (_, d_gain_dz) = sigmoid_and_deriv(inv_sigmoid(p_gain0) + self.fdn_gain_logits[ch]);
            d_fdn_gain_logits[ch] = d_fdn_gain[ch] * gain_span * d_gain_dz;

            let (_, d_r_dz) = bounded_exp_and_deriv(self.fdn_rad_log[ch], b.max_fdn_rad_log);
            let fdn_rad_mono0 = 0.5 * (baseline.fdn_rad_l[ch] + baseline.fdn_rad_r[ch]);
            d_fdn_rad_log[ch] = d_fdn_rad_mono[ch] * fdn_rad_mono0 * d_r_dz;
        }

        PassiveBodyBpttGradients {
            d_damp_knots,
            d_admittance_knots,
            d_rad_gain_knots,
            d_rad_parity_knots,
            d_fdn_phi_logits,
            d_fdn_gain_logits,
            d_fdn_rad_log,
        }
    }

    /// Projects and applies this Stage-2 passive operator preset directly onto a live
    /// [`ModalBank`], its drive/radiation slices, and an optional [`UnitaryFdnBank`].
    #[allow(clippy::too_many_arguments)]
    pub fn apply_to_modal_and_fdn(
        &self,
        baseline: &PassiveBodyBaseline,
        bank: &mut ModalBank,
        bw_v_out: &mut [f64],
        bw_h_out: &mut [f64],
        rad_l_out: &mut [f64],
        rad_r_out: &mut [f64],
        mut fdn_opt: Option<&mut UnitaryFdnBank>,
        sample_rate_hz: f64,
    ) -> Result<(), &'static str> {
        self.validate()?;
        let ops = self.project(baseline);
        let nm = ops
            .sigma_s_inv
            .len()
            .min(bank.padded_len)
            .min(bw_v_out.len())
            .min(bw_h_out.len())
            .min(rad_l_out.len())
            .min(rad_r_out.len());
        bank.sigma_s_inv[..nm].copy_from_slice(&ops.sigma_s_inv[..nm]);
        bw_v_out[..nm].copy_from_slice(&ops.bw_v[..nm]);
        bw_h_out[..nm].copy_from_slice(&ops.bw_h[..nm]);
        rad_l_out[..nm].copy_from_slice(&ops.rad_l[..nm]);
        rad_r_out[..nm].copy_from_slice(&ops.rad_r[..nm]);
        bank.prepare(sample_rate_hz)?;

        if let Some(ref mut fdn) = fdn_opt {
            fdn.prepare(sample_rate_hz)?;
            let fc = fdn.channels.min(ops.fdn_gain.len());
            for ch in 0..fc {
                fdn.set_port_angle(ch, ops.fdn_phi[ch]);
                let g = ops.fdn_gain[ch].clamp(1e-6, 0.999_999_999);
                let tau = fdn.lens[ch] as f64 / sample_rate_hz.max(1.0);
                let rt60 = (-6.907_755_278_982_137 * tau / g.ln()).clamp(1e-3, 120.0);
                fdn.set_rt60_seconds(ch, rt60, sample_rate_hz);
                fdn.gain[ch] = g;
                fdn.rad_l[ch] = ops.fdn_rad_l[ch];
                fdn.rad_r[ch] = ops.fdn_rad_r[ch];
            }
        }
        Ok(())
    }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-36.0, 36.0)).exp())
}

#[inline]
fn sigmoid_and_deriv(x: f64) -> (f64, f64) {
    let s = sigmoid(x);
    let d = if x.abs() >= 36.0 { 0.0 } else { s * (1.0 - s) };
    (s, d)
}

#[inline]
fn inv_sigmoid(p: f64) -> f64 {
    let pc = p.clamp(1e-7, 1.0 - 1e-7);
    (pc / (1.0 - pc)).ln()
}

#[inline]
fn bounded_exp(z: f64, max_log: f64) -> f64 {
    let l = max_log.max(1e-6);
    (l * (z / l).tanh()).exp()
}

#[inline]
fn bounded_exp_and_deriv(z: f64, max_log: f64) -> (f64, f64) {
    let l = max_log.max(1e-6);
    let t = (z / l).tanh();
    let val = (l * t).exp();
    let deriv = val * (1.0 - t * t);
    (val, deriv)
}

#[inline]
fn mode_dipole_parity(m: usize) -> f64 {
    ((m as f64 + 1.0) * 1.618_033_988_75).sin()
}

#[inline]
fn effective_rbf_width(bounds: &PassiveBodyBpttBounds, n_knots: usize) -> f64 {
    if bounds.rbf_width > 0.0 {
        return bounds.rbf_width;
    }
    let span = (bounds.f_max_hz / bounds.f_min_hz).ln().max(0.25);
    let spacing = span / (n_knots.saturating_sub(1).max(1) as f64);
    (spacing * 1.15).clamp(0.08, 2.0)
}

fn fill_log_rbf_weights(f_hz: f64, f_min: f64, f_max: f64, width: f64, out: &mut [f64]) {
    let n = out.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        out[0] = 1.0;
        return;
    }
    let lf = f_hz.clamp(f_min, f_max).ln();
    let l0 = f_min.ln();
    let l1 = f_max.ln();
    let inv_w = 1.0 / width.max(1e-4);
    let denom = (n - 1) as f64;
    let mut sum = 0.0_f64;
    for (i, slot) in out.iter_mut().enumerate() {
        let c = l0 + (l1 - l0) * (i as f64) / denom;
        let d = (lf - c) * inv_w;
        let v = (-0.5 * d * d).exp();
        *slot = v;
        sum += v;
    }
    let inv_s = 1.0 / sum.max(1e-30);
    for v in out.iter_mut() {
        *v *= inv_s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phs::{FdnMixerKind, ModalBankSpec, ModalDiscretization};

    #[test]
    fn identity_preset_reproduces_baseline_and_enforces_strict_passivity() {
        let sr = 48_000.0_f64;
        let nm = 24_usize;
        let bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: (0..nm).map(|k| 140.0 + 320.0 * k as f64).collect(),
                sigma_s_inv: (0..nm).map(|k| 4.5 + 1.2 * k as f64).collect(),
                inv_mass: vec![1.0; nm],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sr,
        )
        .unwrap();
        let bw_v = vec![0.35; nm];
        let bw_h = vec![0.18; nm];
        let rad_l = vec![0.42; nm];
        let rad_r = vec![0.38; nm];
        let delays: Vec<f64> = (0..8).map(|c| (17 + 7 * c) as f64 / sr).collect();
        let mut fdn = UnitaryFdnBank::new(
            FdnMixerKind::GivensDiffGfdn8 {
                couple_cos: 0.8,
                couple_sin: 0.6,
            },
            &delays,
            &[0.45; 8],
            0.0,
            sr,
            96_000.0,
        )
        .unwrap();
        for ch in 0..8 {
            fdn.set_port_angle(ch, 0.12 + 0.01 * ch as f64);
        }

        let base =
            PassiveBodyBaseline::from_modal_and_fdn(&bank, nm, &bw_v, &bw_h, &rad_l, &rad_r, Some(&fdn))
                .unwrap();
        let preset = PassiveBodyBpttPreset::identity(
            "test_body",
            &base,
            12,
            6,
            PassiveBodyBpttBounds::default(),
        )
        .unwrap();
        assert_eq!(preset.param_count(), 12 * 3 + 6 + 8 * 3);
        assert!(
            preset.to_flat_vec().iter().all(|&v| v == 0.0),
            "identity preset must be uniformly zero-centered around baseline"
        );

        let ops = preset.project(&base);
        for m in 0..nm {
            assert!((ops.sigma_s_inv[m] - base.sigma_s_inv[m]).abs() < 1e-6);
            assert!((ops.bw_v[m] - base.bw_v[m]).abs() < 1e-12);
            assert!((ops.rad_l[m] - base.rad_l[m]).abs() < 1e-12);
        }
        for ch in 0..8 {
            assert!((ops.fdn_phi[ch] - base.fdn_phi[ch]).abs() < 1e-6);
            assert!((ops.fdn_gain[ch] - base.fdn_gain[ch]).abs() < 1e-6);
        }

        // High-RT60 / tiny-angle baseline (inv_sigmoid outside [-6, 6]) must reproduce exactly at 0.0.
        let mut extreme_base = base.clone();
        extreme_base.fdn_gain.fill(0.9995);
        extreme_base.fdn_phi.fill(0.0005);
        let id_ext = PassiveBodyBpttPreset::identity(
            "high_rt60",
            &extreme_base,
            6,
            0,
            PassiveBodyBpttBounds::default(),
        )
        .unwrap();
        assert!(id_ext.to_flat_vec().iter().all(|&v| v == 0.0));
        let ops_ext = id_ext.project(&extreme_base);
        for ch in 0..8 {
            assert!((ops_ext.fdn_gain[ch] - 0.9995).abs() < 1e-6);
            assert!((ops_ext.fdn_phi[ch] - 0.0005).abs() < 1e-6);
        }

        // Extreme latent perturbation (+/- 100) must project strictly inside passive bounds with finite pullback.
        let mut extreme = preset.clone();
        extreme.copy_from_flat_slice(&vec![100.0; preset.param_count()]).unwrap();
        let ops_hi = extreme.project(&base);
        for &sig in &ops_hi.sigma_s_inv {
            assert!(sig > 0.0 && sig <= extreme.bounds.sigma_max_s_inv);
        }
        for &phi in &ops_hi.fdn_phi {
            assert!((0.0..FRAC_PI_4).contains(&phi));
        }
        for &g in &ops_hi.fdn_gain {
            assert!(g > 0.0 && g < 1.0);
        }
        let g_hi = extreme.pullback_gradients(
            &base,
            &vec![1.0; nm],
            &vec![1.0; nm],
            &vec![1.0; nm],
            &vec![1.0; nm],
            &[1.0; 8],
            &[1.0; 8],
            &[1.0; 8],
        );
        assert!(g_hi.to_flat_vec().iter().all(|v| v.is_finite()));

        extreme.copy_from_flat_slice(&vec![-100.0; preset.param_count()]).unwrap();
        let ops_lo = extreme.project(&base);
        for &sig in &ops_lo.sigma_s_inv {
            assert!(sig >= extreme.bounds.sigma_min_s_inv && sig > 0.0);
        }
        for &phi in &ops_lo.fdn_phi {
            assert!((0.0..FRAC_PI_4).contains(&phi));
        }
        for &g in &ops_lo.fdn_gain {
            assert!(g > 0.0 && g < 1.0);
        }
        let g_lo = extreme.pullback_gradients(
            &base,
            &vec![1.0; nm],
            &vec![1.0; nm],
            &vec![1.0; nm],
            &vec![1.0; nm],
            &[1.0; 8],
            &[1.0; 8],
            &[1.0; 8],
        );
        assert!(g_lo.to_flat_vec().iter().all(|v| v.is_finite()));

        // apply_to_modal_and_fdn handles sample-rate transition cleanly without stale FDN lengths.
        let mut bank_44 = bank.clone();
        let mut fdn_44 = fdn.clone();
        fdn_44.prepare(44_100.0).unwrap();
        let (mut bv, mut bh, mut rl, mut rr) = (bw_v, bw_h, rad_l, rad_r);
        preset
            .apply_to_modal_and_fdn(
                &base,
                &mut bank_44,
                &mut bv,
                &mut bh,
                &mut rl,
                &mut rr,
                Some(&mut fdn_44),
                sr,
            )
            .unwrap();
        assert_eq!(fdn_44.lens, fdn.lens);

        // Allocation-free scalar project_mode_operators & project_fdn_channel must match project() identically.
        let mut varied = preset.clone();
        for (i, v) in varied.damp_knots.iter_mut().enumerate() {
            *v = 0.22 * ((i as f64 * 0.7).sin());
        }
        for (i, v) in varied.admittance_knots.iter_mut().enumerate() {
            *v = -0.18 * ((i as f64 * 0.5).cos());
        }
        for (i, v) in varied.rad_gain_knots.iter_mut().enumerate() {
            *v = 0.25 * ((i as f64 * 0.9).cos());
        }
        for (i, v) in varied.rad_parity_knots.iter_mut().enumerate() {
            *v = -0.15 * ((i as f64 * 1.1).sin());
        }
        for ch in 0..8 {
            varied.fdn_phi_logits[ch] = 0.14 * (ch as f64 - 3.5);
            varied.fdn_gain_logits[ch] = -0.11 * (ch as f64 - 3.0);
            varied.fdn_rad_log[ch] = 0.09 * (ch as f64 - 4.0);
        }
        let ops_v = varied.project(&base);
        for m in 0..nm {
            let (sig, adm, rad) = varied.project_mode_operators(m, base.freq_hz[m], base.sigma_s_inv[m]);
            assert!((sig - ops_v.sigma_s_inv[m]).abs() < 1e-12);
            assert!((base.bw_v[m] * adm - ops_v.bw_v[m]).abs() < 1e-12);
            assert!((base.rad_l[m] * rad - ops_v.rad_l[m]).abs() < 1e-12);
        }
        for ch in 0..8 {
            let (phi, gain, rscale) =
                varied.project_fdn_channel(ch, base.fdn_phi[ch], base.fdn_gain[ch]);
            assert!((phi - ops_v.fdn_phi[ch]).abs() < 1e-12);
            assert!((gain - ops_v.fdn_gain[ch]).abs() < 1e-12);
            assert!((base.fdn_rad_l[ch] * rscale - ops_v.fdn_rad_l[ch]).abs() < 1e-12);
        }
    }
}
