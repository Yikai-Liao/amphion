//! Passive SIMD-padded SoA modal storage and linear discretization backbone.
//!
//! Conservative SAV nonlinearities (`QuarticStretching`, `FactoredAiryShell`,
//! DAFx25 drift regulation, POMA 2025 r-SAV) live in [`crate::phs::modal_sav`].

use crate::math::{exact_oscillator_zoh_2x2, pad_to_simd, simd};
use crate::phs::modal_sav::pad_nonlinearity;
use crate::phs::{ModalDiscretization, PassiveSubsystem, PrimitiveUsageCounters};
use core::ops::Range;
use fearless_simd::Level;
use std::f64::consts::{PI, TAU};

pub use crate::phs::modal_sav::ModalNonlinearity;

const MAX_EXACT_STRAIN_MODES: usize = 192;
// Resolve the leading quartic strain energy of the highest supported spatial mode.
const MAX_EXACT_STRAIN_GRID: usize = 4 * MAX_EXACT_STRAIN_MODES;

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
    /// Precomputed reciprocal `1 / omega_prewarped` (`0.0` for culled modes) for branchless SIMD.
    pub(crate) inv_omega_prewarped: Box<[f64]>,
    /// Active damping array (`0.0` in lossless audit, else `sigma_s_inv`).
    pub sigma_eff: Box<[f64]>,
    /// Precomputed unforced Cayley exact dissipation weight `0.5 * (1 - exp(-2 * sigma * dt))` (`0.0` if culled or lossless).
    pub(crate) diss_weight: Box<[f64]>,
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
    dq_mid: Box<[f64]>,
    dp_mid: Box<[f64]>,
    q_base: Box<[f64]>,
    p_base: Box<[f64]>,
    q_mid_synced: Box<[f64]>,
    p_mid_synced: Box<[f64]>,
    sample_rate_hz: f64,
    simd_level: Level,
    active_mask_hash: u64,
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
            inv_omega_prewarped: z(),
            sigma_eff: z(),
            diss_weight: z(),
            inv_mid_denom: z(),
            q: z(),
            p: z(),
            q_mid: z(),
            p_mid: z(),
            nonlinear,
            pitch_ratio: 1.0,
            steps_executed: 0,
            sav_steps_executed: 0,
            dq_mid: z(),
            dp_mid: z(),
            q_base: z(),
            p_base: z(),
            q_mid_synced: vec![f64::NAN; padded_len].into_boxed_slice(),
            p_mid_synced: z(),
            sample_rate_hz,
            simd_level: Level::new(),
            active_mask_hash: 0,
        };
        bank.prepare(sample_rate_hz)?;
        bank.sync_sav_from_state();
        Ok(bank)
    }

    #[inline]
    pub(crate) fn simd_level(&self) -> Level {
        self.simd_level
    }

    /// Returns `true` iff mode `k` is in-bounds and active (not Nyquist-culled).
    #[inline]
    pub fn is_mode_active(&self, k: usize) -> bool {
        k < self.padded_len && self.omega_prewarped[k] > 0.0
    }

    /// Deterministic hash of the current active/culled mode mask (changes on cull transitions).
    #[inline]
    pub fn active_mask_hash(&self) -> u64 {
        self.active_mask_hash
    }

    /// Computes live active effective inverse inertia `sum_{omega[k] > 0} phi_k^2 (* inv_mass_k)`
    /// excluding any Nyquist-culled modes after `prepare()` or `set_pitch_ratio()`.
    #[inline]
    pub fn active_eff_inv_mass(&self, access: &ModalAccess) -> f64 {
        let start = access.window.start.min(self.padded_len);
        let end = access.window.end.min(self.padded_len);
        let is_zoh = self.discretization == ModalDiscretization::ExactZoh;
        let mut eff = 0.0_f64;
        for k in start..end {
            if self.omega_prewarped[k] > 0.0 {
                let p = access.phi[k];
                eff += if is_zoh {
                    p * p * self.inv_mass[k]
                } else {
                    p * p
                };
            }
        }
        eff
    }

    /// Pass 1 (PLIM-SAV-PH) computes `x_mid = x + A_0^{-1} (I - A_0) x`.
    /// Solving for the midpoint increment avoids repeatedly rounding the near-identity
    /// contribution through the denominator. Scratch storage and SIMD kernels are shared
    /// by all audit and damping configurations.
    #[inline]
    pub fn predict_midpoint_simd(&mut self, dt: f64) {
        for k in 0..self.padded_len {
            let hw = 0.5 * dt * self.omega_prewarped[k];
            let inv = self.inv_mid_denom[k];
            let loss = hw * hw + dt * self.sigma_eff[k];
            let dq = (hw * self.p[k] - hw * hw * self.q[k]) * inv;
            let dp = (-hw * self.q[k] - loss * self.p[k]) * inv;
            self.dq_mid[k] = dq;
            self.dp_mid[k] = dp;
            self.q_mid[k] = self.q[k] + dq;
            self.p_mid[k] = self.p[k] + dp;
        }
        self.q_base.copy_from_slice(&self.q);
        self.p_base.copy_from_slice(&self.p);
        self.q_mid_synced.copy_from_slice(&self.q_mid);
        self.p_mid_synced.copy_from_slice(&self.p_mid);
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
        simd::dot3_f64(
            self.simd_level,
            &access.phi[start..end],
            &q_slice[start..end],
            &self.inv_omega_prewarped[start..end],
        )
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
        let synced = self.q_mid == self.q_mid_synced && self.p_mid == self.p_mid_synced;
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
        simd::scatter_midpoint_f64(
            self.simd_level,
            dt,
            force,
            &self.omega_prewarped[start..end],
            &self.inv_mid_denom[start..end],
            &access.phi[start..end],
            &mut self.dq_mid[start..end],
            &mut self.dp_mid[start..end],
        );
        if synced {
            self.q_mid_synced[start..end].copy_from_slice(&self.q_mid[start..end]);
            self.p_mid_synced[start..end].copy_from_slice(&self.p_mid[start..end]);
        } else {
            self.q_mid_synced[0] = f64::NAN;
        }
    }

    /// Scatters an arbitrary modal force profile `phi` into `(q_mid, p_mid)` via adaptive SIMD.
    ///
    /// Culled modes (`omega_prewarped[k] == 0`, `inv_mid_denom[k] == 0`) are masked automatically.
    #[inline]
    pub fn scatter_slice_midpoint_simd(&mut self, phi: &[f64], force: f64, dt: f64) {
        let n = self.padded_len.min(phi.len());
        if n == 0 {
            return;
        }
        let synced = self.q_mid == self.q_mid_synced && self.p_mid == self.p_mid_synced;
        simd::scatter_midpoint_f64(
            self.simd_level,
            dt,
            force,
            &self.omega_prewarped[..n],
            &self.inv_mid_denom[..n],
            &phi[..n],
            &mut self.q_mid[..n],
            &mut self.p_mid[..n],
        );
        simd::scatter_midpoint_f64(
            self.simd_level,
            dt,
            force,
            &self.omega_prewarped[..n],
            &self.inv_mid_denom[..n],
            &phi[..n],
            &mut self.dq_mid[..n],
            &mut self.dp_mid[..n],
        );
        if synced {
            self.q_mid_synced[..n].copy_from_slice(&self.q_mid[..n]);
            self.p_mid_synced[..n].copy_from_slice(&self.p_mid[..n]);
        } else {
            self.q_mid_synced[0] = f64::NAN;
        }
    }

    /// Gathers exact `q_mid` boundary-slope effort `scale * sum_k beta_k * q_mid_k` via SIMD.
    ///
    /// Invariant: culled modes maintain `q_mid[k] == 0.0`, so they contribute identically zero.
    #[inline]
    pub fn gather_bridge_slope(&self, beta: &[f64], scale: f64) -> f64 {
        let n = self.padded_len.min(beta.len());
        if n == 0 || scale == 0.0 {
            return 0.0;
        }
        simd::dot_f64(self.simd_level, &beta[..n], &self.q_mid[..n]) * scale
    }

    /// Computes exact diagonal Schur mobility for a `q`-coordinate boundary-slope port:
    /// `Y_slope = sum_{omega[k] > 0} (beta_k * scale)^2 * (1 + dt * sigma_k) * inv_mid_denom[k]`.
    #[inline]
    pub fn bridge_slope_mobility(&self, beta: &[f64], scale: f64, dt: f64) -> f64 {
        let n = self.padded_len.min(beta.len());
        let mut sum = 0.0_f64;
        for (k, &beta_k) in beta.iter().enumerate().take(n) {
            if self.omega_prewarped[k] > 0.0 {
                let b = beta_k * scale;
                sum += b * b * (1.0 + dt * self.sigma_eff[k]) * self.inv_mid_denom[k];
            }
        }
        sum
    }

    /// Computes exact skew cross-mobility between a `q`-coordinate boundary-slope port and a
    /// `p`-coordinate velocity access `vel_phi`:
    /// `Y_cross = sum_{omega[k] > 0} (beta_k * scale) * vel_phi[k] * (half_dt * omega_k) * inv_mid_denom[k]`.
    #[inline]
    pub fn slope_velocity_cross(
        &self,
        beta: &[f64],
        scale: f64,
        vel_phi: &[f64],
        half_dt: f64,
    ) -> f64 {
        let n = self.padded_len.min(beta.len()).min(vel_phi.len());
        let mut sum = 0.0_f64;
        for (k, &beta_k) in beta.iter().enumerate().take(n) {
            let w = self.omega_prewarped[k];
            if w > 0.0 {
                sum += (beta_k * scale) * vel_phi[k] * (half_dt * w) * self.inv_mid_denom[k];
            }
        }
        sum
    }

    /// Scatters a boundary-slope Schur reaction `lam` through the exact midpoint adjoint into
    /// `(q_mid, p_mid)`, automatically skipping Nyquist-culled modes (`omega_prewarped[k] <= 0`).
    /// Applying `A_0^{-1} = inv_mid_denom * [[1 + dt * sigma_eff, h * w], [-h * w, 1]]`
    /// to the `q`-port slope reaction `[h * lam * scale * beta_k, 0]^T` yields
    /// `(dq, dp) = (d_sig * sc, -(h * w) * sc)`, keeping the midpoint coordinates consistent.
    #[inline]
    pub fn scatter_bridge_slope(&mut self, beta: &[f64], scale: f64, lam: f64, dt: f64) {
        if lam == 0.0 || scale == 0.0 {
            return;
        }
        let n = self.padded_len.min(beta.len());
        let h = 0.5 * dt;
        let h_v_scale = h * lam * scale;
        let synced = self.q_mid == self.q_mid_synced && self.p_mid == self.p_mid_synced;
        for (k, &beta_k) in beta.iter().enumerate().take(n) {
            let w = self.omega_prewarped[k];
            if w > 0.0 {
                let d_sig = 1.0 + dt * self.sigma_eff[k];
                let sc = h_v_scale * beta_k * self.inv_mid_denom[k];
                self.dq_mid[k] += d_sig * sc;
                self.dp_mid[k] -= (h * w) * sc;
                self.q_mid[k] += d_sig * sc;
                self.p_mid[k] -= (h * w) * sc;
            }
        }
        if synced {
            self.q_mid_synced.copy_from_slice(&self.q_mid);
            self.p_mid_synced.copy_from_slice(&self.p_mid);
        } else {
            self.q_mid_synced[0] = f64::NAN;
        }
    }

    /// Pass 3b: reflects `q = 2*q_mid - q` and `p = 2*p_mid - p` via adaptive SIMD.
    #[inline]
    pub fn reflect_state_simd(&mut self) {
        self.steps_executed += 1;
        if self.q == self.q_base
            && self.p == self.p_base
            && self.q_mid == self.q_mid_synced
            && self.p_mid == self.p_mid_synced
        {
            simd::axpy_f64(self.simd_level, 2.0, &self.dq_mid, &mut self.q);
            simd::axpy_f64(self.simd_level, 2.0, &self.dp_mid, &mut self.p);
        } else {
            simd::reflect_state_f64(
                self.simd_level,
                &mut self.q,
                &mut self.p,
                &self.q_mid,
                &self.p_mid,
            );
        }
        if !self.q_mid_synced.is_empty() {
            self.q_mid_synced[0] = f64::NAN;
        }
    }

    /// Pass 3 (single-port fast path): scatters `force` into `(q_mid, p_mid)` and reflects state.
    #[inline]
    pub fn scatter_and_reflect_simd(&mut self, access: &ModalAccess, force: f64, dt: f64) {
        self.scatter_midpoint_simd(access, force, dt);
        self.reflect_state_simd();
    }

    /// Direct step for uncoupled or externally forced exact Cayley or ZOH modal evolution.
    pub fn step_exact_simd(&mut self, ext_force_access: Option<(&ModalAccess, f64)>) {
        let _ = self.step_exact_inner(ext_force_access, false);
    }

    /// Direct step returning exact genuine physical modal dissipation `dissipated_j >= 0` (J).
    ///
    /// Computes physical damping dissipation directly from `sigma_eff` (never back-solved
    /// from `E_before - E_after`):
    /// - Forced Cayley: exact Theorem 1 midpoint dissipation `2 * dt * sum sigma_eff * p_mid^2`.
    /// - Unforced Cayley: exact exponential contraction `0.5 * sum (1 - exp(-2*sigma*dt)) * (q^2 + p^2)`.
    /// - `ExactZoh`: exact analytical integral `int_0^dt 2 * m * sigma * v(t)^2 dt`.
    pub fn step_exact_simd_with_dissipation(
        &mut self,
        ext_force_access: Option<(&ModalAccess, f64)>,
    ) -> f64 {
        self.step_exact_inner(ext_force_access, true)
    }

    fn step_exact_inner(
        &mut self,
        ext_force_access: Option<(&ModalAccess, f64)>,
        compute_diss: bool,
    ) -> f64 {
        let dt = 1.0 / self.sample_rate_hz;
        if let Some((access, force)) = ext_force_access
            && self.discretization != ModalDiscretization::ExactZoh
        {
            self.predict_midpoint_simd(dt);
            self.scatter_and_reflect_simd(access, force, dt);
            return if compute_diss {
                self.midpoint_dissipation_j(dt)
            } else {
                0.0
            };
        }
        let diss = if compute_diss && !self.lossless_audit {
            if self.discretization == ModalDiscretization::ExactZoh {
                self.exact_zoh_dissipation_j(ext_force_access, dt)
            } else {
                simd::weighted_modal_energy_f64(
                    self.simd_level,
                    &self.diss_weight,
                    &self.q,
                    &self.p,
                )
            }
        } else {
            0.0
        };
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
        diss
    }

    fn exact_zoh_dissipation_j(
        &self,
        ext_force_access: Option<(&ModalAccess, f64)>,
        dt: f64,
    ) -> f64 {
        let mut total = 0.0_f64;
        for k in 0..self.padded_len {
            let w0 = self.omega_prewarped[k];
            let sig = self.sigma_eff[k];
            if w0 <= 0.0 || sig <= 0.0 {
                continue;
            }
            let f_ext = ext_force_access
                .and_then(|(acc, f)| {
                    (k >= acc.window.start && k < acc.window.end).then_some(acc.phi[k] * f)
                })
                .unwrap_or(0.0);
            let m = 1.0 / self.inv_mass[k];
            let q_tilde = self.q[k] - (f_ext * self.inv_mass[k]) / (w0 * w0);
            let v0 = self.p[k];
            if sig < w0 - 1e-12 {
                let wd = (w0 * w0 - sig * sig).sqrt();
                let a = v0;
                let b = (-w0 * w0 * q_tilde - sig * v0) / wd;
                let e2 = (-2.0 * sig * dt).exp();
                let one_m_e2 = -(-2.0 * sig * dt).exp_m1();
                let (s_wd, c_wd) = (wd * dt).sin_cos();
                let sin2 = 2.0 * s_wd * c_wd;
                let one_m_e2_cos2 = one_m_e2 + e2 * (2.0 * s_wd * s_wd);
                let inv_w02 = 1.0 / (w0 * w0);
                let i_const = 0.5 * (a * a + b * b) * one_m_e2;
                let i_cos =
                    0.5 * sig * (a * a - b * b) * inv_w02 * (sig * one_m_e2_cos2 + wd * e2 * sin2);
                let i_sin = sig * a * b * inv_w02 * (wd * one_m_e2_cos2 - sig * e2 * sin2);
                total += (m * (i_const + i_cos + i_sin)).max(0.0);
            } else if sig > w0 + 1e-12 {
                // Exact closed-form analytical integral for overdamped oscillator:
                // v(t) = A * exp(r1 * t) + B * exp(r2 * t), r1 = -w0^2 / (sig + g), r2 = -(sig + g).
                let g = (sig * sig - w0 * w0).sqrt();
                let r1 = -(w0 * w0) / (sig + g);
                let r2 = -(sig + g);
                let inv_2g = 0.5 / g;
                let coeff_a = (-w0 * w0 * q_tilde + r1 * v0) * inv_2g;
                let coeff_b = (w0 * w0 * q_tilde - r2 * v0) * inv_2g;
                let exp_int = |lam: f64| -> f64 {
                    let x = lam * dt;
                    if x.abs() < 1e-12 {
                        dt * (1.0 + 0.5 * x)
                    } else {
                        x.exp_m1() / lam
                    }
                };
                let int_v2 = coeff_a * coeff_a * exp_int(2.0 * r1)
                    + 2.0 * coeff_a * coeff_b * exp_int(-2.0 * sig)
                    + coeff_b * coeff_b * exp_int(2.0 * r2);
                total += (2.0 * m * sig * int_v2).max(0.0);
            } else {
                // Exact closed-form analytical integral for critically damped oscillator (sig == w0):
                // v(t) = exp(-sig * t) * (a + b * t), int_0^dt 2*sig*exp(-2*sig*t)*(a + b*t)^2 dt.
                let a = v0;
                let b = -w0 * w0 * q_tilde - sig * v0;
                let u = 2.0 * sig * dt;
                let (j0, j1, j2) = if u >= 1e-3 {
                    let e_u = (-u).exp();
                    let j0 = -(-u).exp_m1();
                    let inv_2s = 0.5 / sig;
                    let j1 = (j0 - u * e_u) * inv_2s;
                    let j2 = (2.0 * j0 - u * (u + 2.0) * e_u) * inv_2s * inv_2s;
                    (j0, j1, j2)
                } else {
                    // Cancellation-free Taylor series for tiny u = 2 * sig * dt < 1e-3 (< 1e-24 err).
                    let moment = |k: usize| -> f64 {
                        let mut sum = 0.0_f64;
                        let mut term = 1.0_f64;
                        for n in 0..7_usize {
                            if n > 0 {
                                term *= -u / (n as f64);
                            }
                            sum += term / ((n + k + 1) as f64);
                        }
                        2.0 * sig * dt.powi((k + 1) as i32) * sum
                    };
                    (moment(0), moment(1), moment(2))
                };
                total += (m * (a * a * j0 + 2.0 * a * b * j1 + b * b * j2)).max(0.0);
            }
        }
        total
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
        self.sync_sav_from_state();
    }

    /// Retunes all modal frequencies by continuous multiplier `ratio` and returns the exact
    /// mechanical stretching/stopping work (`J`) performed on ringing modes.
    pub fn set_pitch_ratio_work_j(&mut self, ratio: f64) -> f64 {
        let e_before = self.hamiltonian_energy_j();
        self.set_pitch_ratio(ratio);
        self.hamiltonian_energy_j() - e_before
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
        let mut hash = 0xCBF2_9CE4_8422_2325_u64 ^ (self.padded_len as u64);
        for k in 0..self.padded_len {
            let f = self.freq_hz[k] * self.pitch_ratio;
            if f <= 0.0 || f >= nyquist_cap || !f.is_finite() {
                self.cull_mode(k);
                hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
                continue;
            }
            active += 1;
            hash = (hash ^ ((k as u64).wrapping_add(1))).wrapping_mul(0x0000_0100_0000_01B3);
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
        self.active_mask_hash = hash;
    }

    fn cull_mode(&mut self, k: usize) {
        self.omega_prewarped[k] = 0.0;
        self.inv_omega_prewarped[k] = 0.0;
        self.sigma_eff[k] = 0.0;
        self.diss_weight[k] = 0.0;
        self.inv_mid_denom[k] = 0.0;
        (self.a_qq[k], self.a_qp[k], self.a_pq[k], self.a_pp[k]) = (0.0, 0.0, 0.0, 0.0);
        (self.zoh_q[k], self.zoh_v[k], self.q[k], self.p[k]) = (0.0, 0.0, 0.0, 0.0);
        self.dq_mid[k] = 0.0;
        self.dp_mid[k] = 0.0;
        (self.q_mid[k], self.p_mid[k]) = (0.0, 0.0);
    }

    fn discretize_mode(&mut self, k: usize, w0: f64, sig: f64, dt: f64) {
        if self.discretization == ModalDiscretization::ExactZoh {
            self.omega_prewarped[k] = w0;
            self.inv_omega_prewarped[k] = if w0 > 0.0 { 1.0 / w0 } else { 0.0 };
            self.diss_weight[k] = 0.0;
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
        let om = if prewarp { (2.0 / dt) * a } else { w0 };
        let w_old = self.omega_prewarped[k];
        if w_old > 0.0 && om > 0.0 && om != w_old {
            // Preserve physical displacement x[k] = q[k] / omega[k] across frequency changes.
            self.q[k] *= om / w_old;
        }
        self.omega_prewarped[k] = om;
        self.inv_omega_prewarped[k] = if om > 0.0 { 1.0 / om } else { 0.0 };
        self.diss_weight[k] = if sig > 0.0 {
            0.5 * (-(-2.0 * sig * dt).exp_m1())
        } else {
            0.0
        };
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
        self.dq_mid.fill(0.0);
        self.dp_mid.fill(0.0);
        if !self.q_mid_synced.is_empty() {
            self.q_mid_synced[0] = f64::NAN;
        }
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

/// Shared mass-normalized 2-polarization exact transverse-strain SAV
/// (Ducceschi, Russo & Webb, *Proc. DAFx* 2026, Eqs. 4-19).
///
/// # Potential and information hiding
/// Integrates `V = (EA_eff - T_0) / 2 * integral (sqrt(1 + z_v^2 + z_h^2) - 1)^2 dx`
/// using midpoint spatial quadrature, where `z_b` is the displacement slope. Every active
/// finite-frequency coordinate with positive prepared omega participates, including
/// coordinates retaining zero basis columns. The `N`-point midpoint rule on `[0, 1]` integrates
/// `cos(2 * r * pi * xi)` without aliasing for `1 <= r < N` (odd harmonics vanish by
/// symmetry). Thus `N >= 4 * M` de-aliases the strain Taylor series through sextic order
/// (`r_max = 3 * M < 4 * M`) for all `M <= 192`, and converges the full non-polynomial
/// integrand and gradient on physical string slope profiles. A shared scalar `r_sav = sqrt(2 * (V + shift_c0))` couples both polarizations.
/// Hides basis assembly, SIMD midpoint operations, drift regulation and active-mode masking.
///
/// # Contract
/// Both coupled [`ModalBank`]s must use `PrewarpedCayley` or `RationalCayley` unit-energy
/// coordinates (`nonlinear: None`) and matching `lossless_audit` flags. Calling
/// [`Self::step_dual_pol`] or
/// [`crate::phs::UnilateralBarrierBedSav::step_bed_with_coupled_quartic_sav`] preserves the
/// discrete Hamiltonian `H_v + H_h + 0.5 * r_sav^2` to machine precision (`< 1e-12`) with zero
/// heap allocation. Rebuild geometry after changing the banks' modal basis.
///
/// # Failure semantics
/// [`Self::new`] rejects non-finite parameters, `EA_eff < T_0`, non-positive tension,
/// mass density, length or energy shift, negative drift gain, and active coordinates
/// beyond the exact-strain basis capacity.
#[derive(Clone, Debug)]
pub struct CoupledQuarticSav {
    /// Strict positivity shift `C_0 > 0` (`J`).
    pub shift_c0: f64,
    /// Risse–Hélie–Bilbao (*DAFx* 2025) skew-symmetric drift-regulator gain `lambda >= 0`.
    pub drift_lambda: f64,
    g_v_scratch: Box<[f64]>,
    g_h_scratch: Box<[f64]>,
    exact_g: f64,
    exact_h_grid: f64,
    exact_grid_points: usize,
    exact_modes_v: usize,
    exact_modes_h: usize,
    exact_rx_v: Box<[f64]>,
    exact_rx_h: Box<[f64]>,
    /// Single shared scalar auxiliary variable `r_sav = sqrt(2 * (V + C_0))`.
    pub r_sav: f64,
    /// Step execution counter for Gate G9 primitive verification.
    pub steps_executed: u64,
}

impl CoupledQuarticSav {
    /// Constructs the exact transverse-strain SAV at rest from finite SI geometry.
    /// Requires `EA_eff >= tension_n > 0`, positive density, length and energy shift,
    /// and a non-negative drift gain. Invalid geometry returns an error.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ea_eff: f64,
        tension_n: f64,
        linear_mass_kg_m: f64,
        length_m: f64,
        shift_c0: f64,
        drift_lambda: f64,
        bank_v: &ModalBank,
        bank_h: &ModalBank,
    ) -> Result<Self, &'static str> {
        if !shift_c0.is_finite()
            || shift_c0 <= 0.0
            || !drift_lambda.is_finite()
            || drift_lambda < 0.0
        {
            return Err("exact-strain SAV requires finite shift_c0 > 0 and drift_lambda >= 0");
        }
        let mut sav = Self {
            shift_c0,
            drift_lambda,
            g_v_scratch: vec![0.0; bank_v.padded_len.max(MAX_EXACT_STRAIN_MODES)]
                .into_boxed_slice(),
            g_h_scratch: vec![0.0; bank_h.padded_len.max(MAX_EXACT_STRAIN_MODES)]
                .into_boxed_slice(),
            exact_g: 0.0,
            exact_h_grid: 0.0,
            exact_grid_points: 0,
            exact_modes_v: 0,
            exact_modes_h: 0,
            exact_rx_v: vec![0.0; MAX_EXACT_STRAIN_GRID * MAX_EXACT_STRAIN_MODES]
                .into_boxed_slice(),
            exact_rx_h: vec![0.0; MAX_EXACT_STRAIN_GRID * MAX_EXACT_STRAIN_MODES]
                .into_boxed_slice(),
            r_sav: (2.0 * shift_c0).sqrt(),
            steps_executed: 0,
        };
        sav.set_exact_strain_geometry(
            ea_eff,
            tension_n,
            linear_mass_kg_m,
            length_m,
            bank_v,
            bank_h,
        )?;
        Ok(sav)
    }

    /// Updates pointwise geometrically exact transverse strain from validated SI geometry.
    /// Builds the spatial basis in place and rejects excess active modal order before
    /// changing geometry. Inactive coordinates preserve their original spatial indices.
    pub fn set_exact_strain_geometry(
        &mut self,
        ea_eff: f64,
        tension_n: f64,
        linear_mass_kg_m: f64,
        length_m: f64,
        bank_v: &ModalBank,
        bank_h: &ModalBank,
    ) -> Result<(), &'static str> {
        let g = ea_eff - tension_n;
        if !ea_eff.is_finite()
            || !tension_n.is_finite()
            || tension_n <= 0.0
            || !linear_mass_kg_m.is_finite()
            || !length_m.is_finite()
            || linear_mass_kg_m <= 0.0
            || length_m <= 0.0
            || !g.is_finite()
            || g < 0.0
            || !self.shift_c0.is_finite()
            || self.shift_c0 <= 0.0
        {
            return Err(
                "exact-strain geometry requires finite non-negative G and positive SI geometry/shift",
            );
        }
        let active_mode_span = |bank: &ModalBank| {
            bank.freq_hz
                .iter()
                .zip(&bank.omega_prewarped)
                .rposition(|(f, w)| f.is_finite() && *w > 0.0)
                .map_or(0, |k| k + 1)
        };
        let modes_v = active_mode_span(bank_v);
        let modes_h = active_mode_span(bank_h);
        if modes_v > MAX_EXACT_STRAIN_MODES || modes_h > MAX_EXACT_STRAIN_MODES {
            return Err("active modes exceed exact-strain basis capacity");
        }
        self.exact_g = g;
        self.exact_grid_points = (4 * modes_v.max(modes_h)).max(128);
        self.exact_h_grid = length_m / self.exact_grid_points as f64;
        self.exact_modes_v = modes_v;
        self.exact_modes_h = modes_h;
        let norm = (2.0 / (linear_mass_kg_m * length_m)).sqrt();
        self.exact_rx_v.fill(0.0);
        self.exact_rx_h.fill(0.0);
        for l in 0..self.exact_grid_points {
            let xi = (l as f64 + 0.5) / self.exact_grid_points as f64;
            for k in 0..self.exact_modes_v {
                if bank_v.freq_hz[k].is_finite() && bank_v.omega_prewarped[k] > 0.0 {
                    let n = (k + 1) as f64;
                    self.exact_rx_v[l * MAX_EXACT_STRAIN_MODES + k] =
                        norm * n * PI / length_m * (n * PI * xi).cos();
                }
            }
            for k in 0..self.exact_modes_h {
                if bank_h.freq_hz[k].is_finite() && bank_h.omega_prewarped[k] > 0.0 {
                    let n = (k + 1) as f64;
                    self.exact_rx_h[l * MAX_EXACT_STRAIN_MODES + k] =
                        norm * n * PI / length_m * (n * PI * xi).cos();
                }
            }
        }
        Ok(())
    }

    fn exact_strain_eval(
        &self,
        bank_v: &ModalBank,
        bank_h: &ModalBank,
        midpoint: bool,
        mut grad_v: Option<&mut [f64]>,
        mut grad_h: Option<&mut [f64]>,
    ) -> f64 {
        let qv = if midpoint { &bank_v.q_mid } else { &bank_v.q };
        let qh = if midpoint { &bank_h.q_mid } else { &bank_h.q };
        if let Some(g) = grad_v.as_deref_mut() {
            g.fill(0.0);
        }
        if let Some(g) = grad_h.as_deref_mut() {
            g.fill(0.0);
        }
        let nv = self.exact_modes_v;
        let nh = self.exact_modes_h;
        let mut xv = [0.0_f64; MAX_EXACT_STRAIN_MODES];
        let mut xh = [0.0_f64; MAX_EXACT_STRAIN_MODES];
        for k in 0..nv {
            xv[k] = qv[k] * bank_v.inv_omega_prewarped[k];
        }
        for k in 0..nh {
            xh[k] = qh[k] * bank_h.inv_omega_prewarped[k];
        }
        let level = bank_v.simd_level();
        let mut v = 0.0;
        for l in 0..self.exact_grid_points {
            let row = l * MAX_EXACT_STRAIN_MODES;
            let zv_l = simd::dot_f64(level, &self.exact_rx_v[row..row + nv], &xv[..nv]);
            let zh_l = simd::dot_f64(level, &self.exact_rx_h[row..row + nh], &xh[..nh]);
            let z2 = zv_l * zv_l + zh_l * zh_l;
            let r = (1.0 + z2).sqrt();
            let dr = z2 / (r + 1.0);
            let stress = self.exact_g * dr / r;
            v += 0.5 * self.exact_g * dr * dr;
            if let Some(g) = grad_v.as_deref_mut() {
                simd::axpy_f64(
                    level,
                    stress * zv_l * self.exact_h_grid,
                    &self.exact_rx_v[row..row + nv],
                    &mut g[..nv],
                );
            }
            if let Some(g) = grad_h.as_deref_mut() {
                simd::axpy_f64(
                    level,
                    stress * zh_l * self.exact_h_grid,
                    &self.exact_rx_h[row..row + nh],
                    &mut g[..nh],
                );
            }
        }
        v * self.exact_h_grid
    }

    /// Evaluates the exact-strain potential and its power-conjugate displacement gradients.
    /// In Amphion's unit-energy coordinates `q_k = omega_tilde_k * x_k` and
    /// `p_k = dx_k/dt`, these outputs satisfy `dV/dt = r * sum(g_k * p_k)` with
    /// `r = sqrt(2 * (V + C_0))` and `g_k = (dV/dx_k) / r`.
    /// Returns an error when either output buffer is shorter than its active basis.
    pub fn exact_strain_power_gradient(
        &self,
        bank_v: &ModalBank,
        bank_h: &ModalBank,
        grad_v: &mut [f64],
        grad_h: &mut [f64],
    ) -> Result<f64, &'static str> {
        if grad_v.len() < self.exact_modes_v || grad_h.len() < self.exact_modes_h {
            return Err("exact-strain gradient buffers must cover all active modes");
        }
        let v = self.exact_strain_eval(bank_v, bank_h, false, Some(grad_v), Some(grad_h));
        let inv_r = 1.0 / (2.0 * (v + self.shift_c0)).max(1.0e-30).sqrt();
        for g in grad_v.iter_mut().take(self.exact_modes_v) {
            *g *= inv_r;
        }
        for g in grad_h.iter_mut().take(self.exact_modes_h) {
            *g *= inv_r;
        }
        Ok(v)
    }

    /// Coupled exact transverse-strain potential (`J`).
    #[inline]
    pub fn potential(&self, bank_v: &ModalBank, bank_h: &ModalBank) -> f64 {
        self.exact_strain_eval(bank_v, bank_h, false, None, None)
    }

    /// Recomputes `r_sav = sqrt(2 * (V(q_v, q_h) + shift_c0))` from current bank states.
    #[inline]
    pub fn sync_from_state(&mut self, bank_v: &ModalBank, bank_h: &ModalBank) {
        let v = self.potential(bank_v, bank_h);
        self.r_sav = (2.0 * (v + self.shift_c0)).max(0.0).sqrt();
    }

    /// Stored shared SAV auxiliary energy `0.5 * r_sav^2` (`J`).
    #[inline]
    pub fn sav_energy_j(&self) -> f64 {
        0.5 * self.r_sav * self.r_sav
    }

    /// Evaluates coupled SAV gradients at the already-predicted linear midpoints `(q_mid, p_mid)`
    /// into internal scratch buffers, returning `(r_old, s0, m_gg, delta_kc)`.
    pub(crate) fn prepare_midpoint_gradients(
        &mut self,
        bank_v: &ModalBank,
        bank_h: &ModalBank,
        dt: f64,
    ) -> (f64, f64, f64, f64) {
        let nv = bank_v.padded_len.min(self.g_v_scratch.len());
        let nh = bank_h.padded_len.min(self.g_h_scratch.len());
        let (inv_denom_e, reg_scale) = {
            let mut exact_gv = [0.0_f64; MAX_EXACT_STRAIN_MODES];
            let mut exact_gh = [0.0_f64; MAX_EXACT_STRAIN_MODES];
            let v = self.exact_strain_eval(
                bank_v,
                bank_h,
                true,
                Some(&mut exact_gv),
                Some(&mut exact_gh),
            );
            let n_v = self
                .exact_modes_v
                .min(self.g_v_scratch.len())
                .min(exact_gv.len());
            let n_h = self
                .exact_modes_h
                .min(self.g_h_scratch.len())
                .min(exact_gh.len());
            self.g_v_scratch.fill(0.0);
            self.g_h_scratch.fill(0.0);
            self.g_v_scratch[..n_v].copy_from_slice(&exact_gv[..n_v]);
            self.g_h_scratch[..n_h].copy_from_slice(&exact_gh[..n_h]);
            let denom = (2.0 * (v + self.shift_c0)).max(1e-30).sqrt();
            let level = bank_v.simd_level();
            let reg = if self.drift_lambda > 0.0 {
                let current = self.potential(bank_v, bank_h);
                let eps = self.r_sav - (2.0 * (current + self.shift_c0)).max(1e-30).sqrt();
                let norm = simd::dot_f64(level, &bank_v.p_mid[..nv], &bank_v.p_mid[..nv])
                    + simd::dot_f64(level, &bank_h.p_mid[..nh], &bank_h.p_mid[..nh])
                    + 1e-18;
                -self.drift_lambda * eps / norm
            } else {
                0.0
            };
            (1.0 / denom, reg)
        };
        for k in 0..nv {
            self.g_v_scratch[k] = self.g_v_scratch[k] * inv_denom_e + reg_scale * bank_v.p_mid[k];
        }
        for k in 0..nh {
            self.g_h_scratch[k] = self.g_h_scratch[k] * inv_denom_e + reg_scale * bank_h.p_mid[k];
        }

        let level = bank_v.simd_level();

        let s0 = simd::dot_f64(level, &self.g_v_scratch[..nv], &bank_v.p_mid[..nv])
            + simd::dot_f64(level, &self.g_h_scratch[..nh], &bank_h.p_mid[..nh]);
        let m_gg = simd::dot3_f64(
            level,
            &self.g_v_scratch[..nv],
            &self.g_v_scratch[..nv],
            &bank_v.inv_mid_denom[..nv],
        ) + simd::dot3_f64(
            level,
            &self.g_h_scratch[..nh],
            &self.g_h_scratch[..nh],
            &bank_h.inv_mid_denom[..nh],
        );
        let h = 0.5 * dt;
        (self.r_sav, s0, m_gg, 1.0 + h * h * m_gg)
    }

    #[inline]
    pub(crate) fn vertical_gradient(&self) -> &[f64] {
        &self.g_v_scratch
    }

    /// Commits `r_mid`, scatters `-r_mid` into both banks, reflects state, and returns
    /// total exact physical modal dissipation (`J`, `0.0` in lossless audit).
    pub(crate) fn commit_midpoint_scatter(
        &mut self,
        bank_v: &mut ModalBank,
        bank_h: &mut ModalBank,
        r_mid: f64,
        dt: f64,
    ) -> f64 {
        let dr_mid = r_mid - self.r_sav;
        self.commit_midpoint_scatter_with_dr(bank_v, bank_h, r_mid, dr_mid, dt)
    }

    fn commit_midpoint_scatter_with_dr(
        &mut self,
        bank_v: &mut ModalBank,
        bank_h: &mut ModalBank,
        r_mid: f64,
        dr_mid: f64,
        dt: f64,
    ) -> f64 {
        self.r_sav += 2.0 * dr_mid;
        bank_v.scatter_slice_midpoint_simd(&self.g_v_scratch, -r_mid, dt);
        bank_h.scatter_slice_midpoint_simd(&self.g_h_scratch, -r_mid, dt);
        self.steps_executed += 1;
        bank_v.sav_steps_executed += 1;
        bank_h.sav_steps_executed += 1;
        let diss = bank_v.midpoint_dissipation_j(dt) + bank_h.midpoint_dissipation_j(dt);
        bank_v.reflect_state_simd();
        bank_h.reflect_state_simd();
        diss
    }

    /// Advances one unforced coupled 2-polarization exact-strain SAV midpoint step,
    /// returning exact physical modal dissipation (`J`, `>= 0`).
    #[inline]
    pub fn step_dual_pol(
        &mut self,
        bank_v: &mut ModalBank,
        bank_h: &mut ModalBank,
        dt: f64,
    ) -> f64 {
        self.step_dual_pol_with_lin_energy(bank_v, bank_h, dt).0
    }

    /// Same as [`Self::step_dual_pol`], also returning post-step linear modal energy (`J`).
    /// Uses the banks' SIMD prediction, scatter and reflection operations, shared SIMD
    /// reductions and the pointwise exact-strain gradient with power-balanced drift regulation.
    pub fn step_dual_pol_with_lin_energy(
        &mut self,
        bank_v: &mut ModalBank,
        bank_h: &mut ModalBank,
        dt: f64,
    ) -> (f64, f64) {
        debug_assert!(bank_v.nonlinear.is_none() && bank_h.nonlinear.is_none());
        debug_assert_ne!(bank_v.discretization, ModalDiscretization::ExactZoh);
        debug_assert_ne!(bank_h.discretization, ModalDiscretization::ExactZoh);
        bank_v.predict_midpoint_simd(dt);
        bank_h.predict_midpoint_simd(dt);
        let h = 0.5 * dt;
        let (r_old, s0, m_gg, delta) = self.prepare_midpoint_gradients(bank_v, bank_h, dt);
        let dr_mid = (h * s0 - h * h * m_gg * r_old) / delta;
        let r_mid = r_old + dr_mid;
        let diss = self.commit_midpoint_scatter_with_dr(bank_v, bank_h, r_mid, dr_mid, dt);
        let lin_e = bank_v.hamiltonian_energy_j() + bank_h.hamiltonian_energy_j();
        (diss, lin_e)
    }
}
