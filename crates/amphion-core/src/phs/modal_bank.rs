//! Passive SIMD-padded SoA modal storage and linear discretization backbone.
//!
//! Conservative SAV nonlinearities (`QuarticStretching`, `FactoredAiryShell`,
//! DAFx25 drift regulation, POMA 2025 r-SAV) live in [`crate::phs::modal_sav`].

use crate::math::{exact_oscillator_zoh_2x2, pad_to_simd, simd};
use crate::phs::modal_sav::pad_nonlinearity;
use crate::phs::{ModalDiscretization, PassiveSubsystem, PrimitiveUsageCounters};
use core::ops::Range;
use fearless_simd::Level;
use std::f64::consts::TAU;

pub use crate::phs::modal_sav::ModalNonlinearity;

/// Continuous physical specification used to construct a [`ModalBank`].
#[derive(Clone, Debug)]
pub struct ModalBankSpec {
    /// Continuous modal frequencies in hertz (`> 0`).
    pub freq_hz: Vec<f64>,
    /// Amplitude decay rates `sigma_k >= 0` in `s^-1` (`exp(-sigma_k * t)`).
    pub sigma_s_inv: Vec<f64>,
    /// Inverse modal masses `1 / m_k > 0` in `kg^-1`.
    pub inv_mass: Vec<f64>,
    /// Discretization strategy for the linear modal backbone.
    pub discretization: ModalDiscretization,
    /// Optional built-in conservative SAV self-nonlinearity.
    pub nonlinear: Option<ModalNonlinearity>,
}

/// Spatial projection vector (Modalys-style Access) into a [`ModalBank`].
#[derive(Clone, Debug)]
pub struct ModalAccess {
    /// Mass-normalized mode shapes `phi_k(x_port)` padded to `padded_len`.
    pub phi: Box<[f64]>,
    /// Precomputed effective inverse inertia `sum_k phi_k^2 * inv_mass_k`.
    pub eff_inv_mass: f64,
    /// Optional contiguous active-mode window `[start, end)`.
    pub window: Range<usize>,
}

impl ModalAccess {
    /// Constructs a padded spatial access vector from raw mode shapes for `bank`.
    pub fn from_shapes(raw_phi: &[f64], bank: &ModalBank) -> Self {
        let mut phi = vec![0.0_f64; bank.padded_len].into_boxed_slice();
        let is_zoh = bank.discretization == ModalDiscretization::ExactZoh;
        let mut eff = 0.0_f64;
        for (k, &raw) in raw_phi.iter().take(bank.padded_len).enumerate() {
            if bank.omega_prewarped[k] > 0.0 {
                let s = if is_zoh {
                    raw
                } else {
                    raw * bank.inv_mass[k].sqrt()
                };
                phi[k] = s;
                eff += if is_zoh {
                    s * s * bank.inv_mass[k]
                } else {
                    s * s
                };
            }
        }
        Self {
            phi,
            eff_inv_mass: eff,
            window: 0..bank.padded_len,
        }
    }

    /// Constructs a padded access with already mass-normalized shapes `phi_k`.
    pub fn from_normalized(phi_in: &[f64], padded_len: usize) -> Self {
        let len = pad_to_simd(padded_len.max(phi_in.len()));
        let mut phi = vec![0.0_f64; len].into_boxed_slice();
        let n = phi_in.len().min(len);
        phi[..n].copy_from_slice(&phi_in[..n]);
        let eff = phi.iter().map(|v| v * v).sum();
        Self {
            phi,
            eff_inv_mass: eff,
            window: 0..len,
        }
    }
}

/// Bank of `M` passive modal oscillators in SIMD-padded SoA layout.
#[derive(Clone, Debug)]
pub struct ModalBank {
    /// Count of active modes below the Nyquist culling cutoff (`< 0.44 * sr`).
    pub active_modes: usize,
    /// Length of all SoA arrays (multiple of [`crate::phs::SIMD_PAD`]).
    pub padded_len: usize,
    /// Selected linear discretization scheme.
    pub discretization: ModalDiscretization,
    /// Lossless Hamiltonian audit flag (zeros physical damping `sigma`).
    pub lossless_audit: bool,
    /// Continuous modal frequencies in hertz (`[padded_len]`).
    pub freq_hz: Box<[f64]>,
    /// Continuous amplitude decay rates `sigma_k` in `s^-1` (`[padded_len]`).
    pub sigma_s_inv: Box<[f64]>,
    /// Inverse modal masses `1 / m_k` (`[padded_len]`).
    pub inv_mass: Box<[f64]>,
    /// Discrete 2x2 transition matrix `(a_qq, a_qp, a_pq, a_pp)` (`[padded_len]`).
    pub a_qq: Box<[f64]>,
    /// Discrete transition `(q <- p)` coefficient (`[padded_len]`).
    pub a_qp: Box<[f64]>,
    /// Discrete transition `(p <- q)` coefficient (`[padded_len]`).
    pub a_pq: Box<[f64]>,
    /// Discrete transition `(p <- p)` coefficient (`[padded_len]`).
    pub a_pp: Box<[f64]>,
    /// ZOH displacement force gain (`ExactZoh` only, `[padded_len]`).
    pub zoh_q: Box<[f64]>,
    /// ZOH velocity force gain (`ExactZoh` only, `[padded_len]`).
    pub zoh_v: Box<[f64]>,
    /// Effective discrete angular frequencies `omega_tilde` (`0.0` for culled modes).
    pub omega_prewarped: Box<[f64]>,
    /// Active damping array (`0.0` in lossless audit, else `sigma_s_inv`).
    pub sigma_eff: Box<[f64]>,
    /// Midpoint denominator inverse `1 / (1 + dt * sigma_eff + (0.5 * dt * omega)^2)`.
    pub inv_mid_denom: Box<[f64]>,
    /// Dynamic modal coordinate `q` (`[padded_len]`).
    pub q: Box<[f64]>,
    /// Dynamic modal velocity/momentum `p` (`[padded_len]`).
    pub p: Box<[f64]>,
    /// Pre-allocated midpoint predictor scratch `q_mid` (`[padded_len]`).
    pub q_mid: Box<[f64]>,
    /// Pre-allocated midpoint predictor scratch `p_mid` (`[padded_len]`).
    pub p_mid: Box<[f64]>,
    /// Optional built-in conservative SAV self-nonlinearity.
    pub nonlinear: Option<ModalNonlinearity>,
    /// Live continuous pitch multiplier (`1.0` default; supports fretless portamento/vibrato & timpani pedal).
    pub pitch_ratio: f64,
    /// Step execution counter for Gate G9 primitive-path verification.
    pub steps_executed: u64,
    /// Nonlinear SAV step counter for Gate G9 primitive-path verification.
    pub sav_steps_executed: u64,
    sample_rate_hz: f64,
    simd_level: Level,
}

impl ModalBank {
    /// Builds and discretizes a [`ModalBank`] from continuous physical parameters.
    pub fn from_spec(spec: ModalBankSpec, sample_rate_hz: f64) -> Result<Self, &'static str> {
        let n = spec.freq_hz.len();
        if spec.sigma_s_inv.len() != n || spec.inv_mass.len() != n {
            return Err("modal spec arrays must have equal length");
        }
        let padded_len = pad_to_simd(n);
        let mut freq_hz = vec![0.0_f64; padded_len].into_boxed_slice();
        let mut sigma_s_inv = vec![0.0_f64; padded_len].into_boxed_slice();
        let mut inv_mass = vec![0.0_f64; padded_len].into_boxed_slice();
        for k in 0..n {
            if !spec.freq_hz[k].is_finite()
                || !spec.sigma_s_inv[k].is_finite()
                || !spec.inv_mass[k].is_finite()
                || spec.sigma_s_inv[k] < 0.0
                || spec.inv_mass[k] <= 0.0
            {
                return Err("modal parameters must be finite with sigma >= 0 and inv_mass > 0");
            }
            freq_hz[k] = spec.freq_hz[k];
            sigma_s_inv[k] = spec.sigma_s_inv[k];
            inv_mass[k] = spec.inv_mass[k];
        }
        let nonlinear = spec
            .nonlinear
            .map(|nl| pad_nonlinearity(nl, padded_len))
            .transpose()?;
        let z = || vec![0.0_f64; padded_len].into_boxed_slice();
        let mut bank = Self {
            active_modes: 0,
            padded_len,
            discretization: spec.discretization,
            lossless_audit: false,
            freq_hz,
            sigma_s_inv,
            inv_mass,
            a_qq: z(),
            a_qp: z(),
            a_pq: z(),
            a_pp: z(),
            zoh_q: z(),
            zoh_v: z(),
            omega_prewarped: z(),
            sigma_eff: z(),
            inv_mid_denom: z(),
            q: z(),
            p: z(),
            q_mid: z(),
            p_mid: z(),
            nonlinear,
            pitch_ratio: 1.0,
            steps_executed: 0,
            sav_steps_executed: 0,
            sample_rate_hz,
            simd_level: Level::new(),
        };
        bank.prepare(sample_rate_hz)?;
        bank.sync_sav_from_state();
        Ok(bank)
    }

    #[inline]
    pub(crate) fn simd_level(&self) -> Level {
        self.simd_level
    }

    /// Pass 1 (PLIM-SAV-PH): SIMD midpoint predictor `A_0^{-1} b^n` into `(q_mid, p_mid)`.
    #[inline]
    pub fn predict_midpoint_simd(&mut self, dt: f64) {
        simd::predict_midpoint_f64(
            self.simd_level,
            dt,
            &self.omega_prewarped,
            &self.sigma_eff,
            &self.inv_mid_denom,
            &self.q,
            &self.p,
            &mut self.q_mid,
            &mut self.p_mid,
        );
    }

    /// Computes symmetric port mobility `Y_ab = sum_k phi_a[k] * phi_b[k] * inv_mid_denom[k]`.
    #[inline]
    pub fn port_mobility(&self, a: &ModalAccess, b: &ModalAccess) -> f64 {
        let start = a.window.start.max(b.window.start).min(self.padded_len);
        let end = a.window.end.min(b.window.end).min(self.padded_len);
        if start >= end {
            return 0.0;
        }
        simd::dot3_f64(
            self.simd_level,
            &a.phi[start..end],
            &b.phi[start..end],
            &self.inv_mid_denom[start..end],
        )
    }

    /// Evaluates unconstrained port velocity `dot(access.phi, p_mid)` using adaptive SIMD.
    #[inline]
    pub fn gather_port_velocity(&self, access: &ModalAccess) -> f64 {
        let start = access.window.start.min(self.padded_len);
        let end = access.window.end.min(self.padded_len);
        if start >= end {
            return 0.0;
        }
        simd::dot_f64(
            self.simd_level,
            &access.phi[start..end],
            &self.p_mid[start..end],
        )
    }

    /// Evaluates unconstrained port displacement `dot(access.phi, q_mid / omega)` for Cayley modes.
    #[inline]
    pub fn gather_port_displacement(&self, access: &ModalAccess) -> f64 {
        self.dot_displacement_slice(&self.q_mid, access)
    }

    /// Evaluates current port displacement `dot(access.phi, q / omega)` from live state `q`.
    #[inline]
    pub fn current_port_displacement(&self, access: &ModalAccess) -> f64 {
        self.dot_displacement_slice(&self.q, access)
    }

    #[inline]
    fn dot_displacement_slice(&self, q_slice: &[f64], access: &ModalAccess) -> f64 {
        let start = access.window.start.min(self.padded_len);
        let end = access.window.end.min(self.padded_len);
        if self.discretization == ModalDiscretization::ExactZoh {
            return simd::dot_f64(
                self.simd_level,
                &access.phi[start..end],
                &q_slice[start..end],
            );
        }
        let mut sum = 0.0_f64;
        for k in start..end {
            let w = self.omega_prewarped[k];
            if w > 0.0 {
                sum += access.phi[k] * (q_slice[k] / w);
            }
        }
        sum
    }

    /// Pass 3a: scatters port force `force` into `(q_mid, p_mid)` without reflecting yet.
    #[inline]
    pub fn scatter_midpoint_simd(&mut self, access: &ModalAccess, force: f64, dt: f64) {
        if force == 0.0 {
            return;
        }
        let start = access.window.start.min(self.padded_len);
        let end = access.window.end.min(self.padded_len);
        if start >= end {
            return;
        }
        simd::scatter_midpoint_f64(
            self.simd_level,
            dt,
            force,
            &self.omega_prewarped[start..end],
            &self.inv_mid_denom[start..end],
            &access.phi[start..end],
            &mut self.q_mid[start..end],
            &mut self.p_mid[start..end],
        );
    }

    /// Pass 3b: reflects `q = 2*q_mid - q` and `p = 2*p_mid - p` via adaptive SIMD.
    #[inline]
    pub fn reflect_state_simd(&mut self) {
        self.steps_executed += 1;
        simd::reflect_state_f64(
            self.simd_level,
            &mut self.q,
            &mut self.p,
            &self.q_mid,
            &self.p_mid,
        );
    }

    /// Pass 3 (single-port fast path): scatters `force` into `(q_mid, p_mid)` and reflects state.
    #[inline]
    pub fn scatter_and_reflect_simd(&mut self, access: &ModalAccess, force: f64, dt: f64) {
        self.scatter_midpoint_simd(access, force, dt);
        self.reflect_state_simd();
    }

    /// Direct step for uncoupled or externally forced exact Cayley or ZOH modal evolution.
    pub fn step_exact_simd(&mut self, ext_force_access: Option<(&ModalAccess, f64)>) {
        if let Some((access, force)) = ext_force_access
            && self.discretization != ModalDiscretization::ExactZoh
        {
            let dt = 1.0 / self.sample_rate_hz;
            self.predict_midpoint_simd(dt);
            self.scatter_and_reflect_simd(access, force, dt);
            return;
        }
        self.steps_executed += 1;
        simd::step_matrix2x2_f64(
            self.simd_level,
            &self.a_qq,
            &self.a_qp,
            &self.a_pq,
            &self.a_pp,
            &mut self.q,
            &mut self.p,
        );
        if let Some((access, force)) = ext_force_access {
            let start = access.window.start.min(self.padded_len);
            let end = access.window.end.min(self.padded_len);
            for k in start..end {
                let fk = access.phi[k] * force;
                self.q[k] += self.zoh_q[k] * fk;
                self.p[k] += self.zoh_v[k] * fk;
            }
        }
    }

    /// Smoothly retunes all modal frequencies by continuous multiplier `ratio` without heap allocation.
    pub fn set_pitch_ratio(&mut self, ratio: f64) {
        if !ratio.is_finite() || ratio <= 0.0 {
            return;
        }
        let clamped = ratio.clamp(0.0625, 16.0);
        if (clamped - self.pitch_ratio).abs() <= 1e-12 {
            return;
        }
        self.pitch_ratio = clamped;
        self.rebuild_discrete_tables();
    }

    /// Updates a single mode's continuous frequency in hertz and re-discretizes without allocating.
    pub fn set_mode_frequency_hz(&mut self, mode: usize, freq_hz: f64) {
        if mode < self.padded_len && freq_hz.is_finite() && freq_hz >= 0.0 {
            self.freq_hz[mode] = freq_hz;
            self.rebuild_discrete_tables();
        }
    }

    /// Returns exact discrete modal dissipation `2 * dt * sum_k sigma_eff[k] * p_mid[k]^2`.
    #[inline]
    pub fn midpoint_dissipation_j(&self, dt: f64) -> f64 {
        if self.lossless_audit {
            return 0.0;
        }
        2.0 * dt * simd::dot3_f64(self.simd_level, &self.sigma_eff, &self.p_mid, &self.p_mid)
    }

    /// Returns Gate G9 runtime usage counters for this modal bank.
    #[inline]
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        PrimitiveUsageCounters {
            modal_bank_steps: self.steps_executed,
            modal_sav_steps: self.sav_steps_executed,
            ..PrimitiveUsageCounters::default()
        }
    }

    fn rebuild_discrete_tables(&mut self) {
        let sr = self.sample_rate_hz;
        let dt = 1.0 / sr;
        let nyquist_cap = 0.44 * sr;
        let mut active = 0_usize;
        for k in 0..self.padded_len {
            let f = self.freq_hz[k] * self.pitch_ratio;
            if f <= 0.0 || f >= nyquist_cap || !f.is_finite() {
                self.cull_mode(k);
                continue;
            }
            active += 1;
            let w0 = TAU * f;
            let sig = if self.lossless_audit {
                0.0
            } else {
                self.sigma_s_inv[k]
            };
            self.sigma_eff[k] = sig;
            self.discretize_mode(k, w0, sig, dt);
        }
        self.active_modes = active;
    }

    fn cull_mode(&mut self, k: usize) {
        self.omega_prewarped[k] = 0.0;
        self.sigma_eff[k] = 0.0;
        self.inv_mid_denom[k] = 0.0;
        (self.a_qq[k], self.a_qp[k], self.a_pq[k], self.a_pp[k]) = (0.0, 0.0, 0.0, 0.0);
        (self.zoh_q[k], self.zoh_v[k], self.q[k], self.p[k]) = (0.0, 0.0, 0.0, 0.0);
    }

    fn discretize_mode(&mut self, k: usize, w0: f64, sig: f64, dt: f64) {
        if self.discretization == ModalDiscretization::ExactZoh {
            self.omega_prewarped[k] = w0;
            self.inv_mid_denom[k] = 1.0 / (1.0 + dt * sig + (0.5 * w0 * dt).powi(2));
            let (cqq, cqv, cvq, cvv) = exact_oscillator_zoh_2x2(w0, sig, dt);
            (self.a_qq[k], self.a_qp[k], self.a_pq[k], self.a_pp[k]) = (cqq, cqv, cvq, cvv);
            self.zoh_q[k] = (1.0 - cqq) / (w0 * w0) * self.inv_mass[k];
            self.zoh_v[k] = cqv * self.inv_mass[k];
            return;
        }
        let prewarp = self.discretization == ModalDiscretization::PrewarpedCayley;
        let a = if prewarp {
            (0.5 * w0 * dt).tan()
        } else {
            0.5 * w0 * dt
        };
        self.omega_prewarped[k] = if prewarp { (2.0 / dt) * a } else { w0 };
        let dc = (-sig * dt).exp();
        let inv = 1.0 / (1.0 + a * a);
        let (cs, sn) = ((1.0 - a * a) * inv, 2.0 * a * inv);
        self.inv_mid_denom[k] = 1.0 / (1.0 + dt * sig + a * a);
        (self.a_qq[k], self.a_qp[k], self.a_pq[k], self.a_pp[k]) =
            (dc * cs, dc * sn, -dc * sn, dc * cs);
    }
}

impl PassiveSubsystem for ModalBank {
    fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        self.sample_rate_hz = sample_rate_hz;
        self.rebuild_discrete_tables();
        Ok(())
    }

    fn reset(&mut self) {
        self.q.fill(0.0);
        self.p.fill(0.0);
        self.q_mid.fill(0.0);
        self.p_mid.fill(0.0);
        self.sync_sav_from_state();
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        self.rebuild_discrete_tables();
    }

    fn hamiltonian_energy_j(&self) -> f64 {
        let lin = if self.discretization == ModalDiscretization::ExactZoh {
            let mut sum = 0.0_f64;
            for k in 0..self.padded_len {
                let w = self.omega_prewarped[k];
                if w > 0.0 {
                    let m = 1.0 / self.inv_mass[k];
                    sum += 0.5 * m * ((w * self.q[k]).powi(2) + self.p[k] * self.p[k]);
                }
            }
            sum
        } else {
            simd::modal_energy_f64(self.simd_level, &self.q, &self.p)
        };
        lin + self.sav_energy_j()
    }
}
